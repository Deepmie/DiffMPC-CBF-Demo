"""Run from .codex/workspace with uv run --no-sync python -m unittest test_training."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from diffmpc_cbf_cp.base.batched_qp import boundary_step, solve_qp, ImplicitStep
from metadrive_parallel.env.parallel import ParallelEnv
from metadrive_parallel.system import MetaDriveCost, MetaDriveDynamic, MetaDriveBarrier
from diffmpc_cbf_cp import ParallelDiffMPCBF, SystemParams, SQPStatus


class TrainingTests(unittest.TestCase):
    def test_rank_order(self):
        env = ParallelEnv.__new__(ParallelEnv)
        env._conns = [unittest.mock.Mock() for _ in range(3)]
        env._pending = dict.fromkeys(range(3), 'get_transitor_data')
        env._conn_to_id = {conn: i for i, conn in enumerate(env._conns)}
        for conn in env._conns:
            conn.recv.return_value = ('ok', None)
        for name in 'prefs psirefs nlefts nrights poses headings lengths widths masks'.split():
            setattr(env, '_' + name, np.arange(3))
        with patch('metadrive_parallel.env.parallel.wait', return_value=env._conns[::-1]):
            for field in env.recv_transitor():
                np.testing.assert_array_equal(field, np.arange(3))

    def test_boundary(self):
        d = torch.tensor([[0., -0., -0.5], [0., 1., 2.]])
        torch.testing.assert_close(boundary_step(torch.ones_like(d), d),
                                   torch.tensor([[2.], [torch.inf]]))

    def test_qp_and_adjoint(self):
        # First row hits x0 <= 0.3. Second row is interior. Last constraint is padding.
        Q = torch.eye(2, dtype=torch.double).repeat(2, 1, 1)
        p = Q.new_tensor([[-2., 0.], [-0.2, 0.]]).requires_grad_()
        G = Q.new_tensor([[1., 0.], [0., 0.]]).repeat(2, 1, 1)
        h = Q.new_tensor([[.3, 1.], [.3, 1.]]).requires_grad_()
        A = Q.new_ones(2, 1, 2)
        b = Q.new_zeros(2, 1)
        args = Q, p, G, h, A, b
        sol = solve_qp(*args, 1e-11, 40)
        x = ImplicitStep.apply(*args, *sol)
        torch.testing.assert_close(x, Q.new_tensor([[.3, -.3], [.1, -.1]]))
        x[:, 0].sum().backward()
        torch.testing.assert_close(p.grad, Q.new_tensor([[0., 0.], [-.5, .5]]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(h.grad, Q.new_tensor([[1., 0.], [0., 0.]]), atol=1e-6, rtol=1e-6)

    def test_stage_derivatives(self):
        torch.manual_seed(42)
        cost = MetaDriveCost(4, 2, 5, 4, 2, 10., torch.device('cpu'), torch.double)
        tau = torch.randn(2, 5, 6, dtype=torch.double)
        ps = dict(hid=tau.new_empty(2, 5, 4).uniform_().requires_grad_(),
                  pref=tau.new_empty(2, 5, 2).normal_(), psiref=tau.new_empty(2, 5, 1).normal_(),
                  vref=10.)
        params = ps, dict(hid=0, pref=0, psiref=0, vref=None)
        for order in (1, 2):
            fast = cost.get_cost(tau, params, order)
            ref = cost._cost_func(tau, params, order)
            torch.testing.assert_close(fast, ref)
            grad = lambda v: torch.autograd.grad(v.sum(), ps['hid'])[0]
            torch.testing.assert_close(grad(fast), grad(ref))

    def test_mixed_batch_and_buffered_backward(self):
        torch.manual_seed(42)
        dev, dtype = torch.device("cpu"), torch.double
        cost = MetaDriveCost(4, 2, 5, 4, 2, 10., dev, dtype)
        dyn = MetaDriveDynamic(4, 2, 4, 4.51, .1, .001, dev, dtype)
        bar = MetaDriveBarrier(4, 2, 5, 4, 2, 2, 4.51, 1.852, .001, dev, dtype)
        limit = torch.tensor([5., .785], dtype=dtype)
        mpc = ParallelDiffMPCBF(4, 2, 5, 4, 2, 2, cost, dyn, bar, -limit, limit,
                                dtype=dtype, two_order_mode='heading', max_reg_nums=1)
        x = limit.new_zeros(2, 4)
        x[:, 3] = 8.
        pref = limit.new_zeros(2, 5, 2)
        pref[..., 0] = torch.arange(5)
        road = dict(pref=(pref, 0), psiref=(limit.new_zeros(2, 5, 1), 0))
        widths = limit.new_full((2, 5, 1), 3.5)
        obs = limit.new_zeros(2, 3)
        barrier = dict(**road, nleft=(widths, 0), nright=(widths, 0),
                       maskvc=(obs, 0), lenvc=(obs, 0), widvc=(obs, 0),
                       pvc=(limit.new_zeros(2, 5, 3, 2), 0),
                       psivc=(limit.new_zeros(2, 5, 3, 1), 0))

        def fail_second(*args, **kwargs):
            step, y, z = solve_qp(*args, **kwargs)
            if len(step) > 1:
                step[1] = torch.nan
            return step, y, z

        losses = []
        with patch('diffmpc_cbf_cp.diffmpc_cbf_parallel.solve_qp', fail_second):
            for _ in range(2):
                params = SystemParams(dict(cost=dict(**road, vref=(10., None)), barrier=barrier))
                out, state = mpc(x, params)
                self.assertEqual(state.tolist(), [SQPStatus.CONVERGED.value, SQPStatus.FAILED.value])
                self.assertTrue(out.isfinite().all())
                losses.append(out[:, 4].sum())
        sum(losses).backward()
        grad = torch.cat([param.grad.flatten() for param in cost.parameters()])
        self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_curvature(self):
        dyn = MetaDriveDynamic(4, 2, 4, 4.51, .1, .001, torch.device('cpu'), torch.double)
        tau = torch.tensor([[[0., 0., 0., 6., 0., 0.]]], dtype=torch.double)
        dual = tau.new_tensor([[[-4., 0., 0., 0.]]])
        H = dyn.heading_curvature(tau, dual)
        exact = torch.func.hessian(lambda u: (dyn._define_dynamic_equation(u[None], {}) * dual).sum())(tau[0, 0])
        torch.testing.assert_close(H[0, 0], exact)


if __name__ == '__main__':
    unittest.main()
