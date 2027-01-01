from exp.system import MetaDriveDynamic, MetaDriveCost, MetaDriveBarrier
from diffmpc_cbf_cp import DmcfAdad, SystemParams
from curvature import gauss_newton, weighted_curvature
import numpy as np
import torch


class Monitor(DmcfAdad):

    fast = True

    def _prepare_terms(self, z, params, orders):
        if not self.fast or 2 not in orders:
            return super()._prepare_terms(z, params, orders)
        zero, one, _ = super()._prepare_terms(z, params, tuple(k for k in orders if k != 2))
        # Compute the multiplier contraction before differentiation. Avoid forming
        # time-by-time output Hessians for this stage-separable model.
        blocks = None
        if self._two_order_mode == 'reduced':
            blocks = weighted_curvature(self, z, params, self._Qv)
        return zero, one, dict(cost=gauss_newton(self, params), dynamic=blocks, barrier=None)

    def _constraint_blocks(self, ct, dy, br, dveq, dvneq):
        if self.fast:
            return dy
        return super()._constraint_blocks(ct, dy, br, dveq, dvneq)

    calls = 0
    trials = 0
    eligible = 0
    backtracks = 0

    def _line_search_crd(self, step, eq, ineq, pred, x, params, active):
        lam = ineq.view(self._bsz, self._T, self._ng)
        rows = torch.cat((lam[:, :self._Tm, :5].flatten(1), lam[:, 0, 5:10]), 1)
        self.eligible += int((active & ((rows > 1e-3) & (rows < 1e3-1e-3)).any(1)).sum())
        out = super()._line_search_crd(step, eq, ineq, pred, x, params, active)
        self.trials += int(active.sum())
        self.backtracks += int((active & (out[1] < 1)).sum())
        return out

    def _forward(self, *a, **kw):
        ret = super()._forward(*a, **kw)
        self.calls += 1
        return ret


def solver(method="reduced", ls="active", batch=1, dev="cpu", scale=1.0):
    torch.manual_seed(42)
    device, dtype = torch.device(dev), torch.float64
    ct = MetaDriveCost(7, 2, 5, 15, 10.0, device, dtype)
    dy = MetaDriveDynamic(7, 2, 15, 2.46894, 1.4166, 0.1, 0.55, 0.001, device, dtype)
    dy.load_state_dict(
        torch.load(
            "dynamics.pt",
            map_location="cpu",
            weights_only=True,
        )["state_dict"])
    dy.requires_grad_(False).eval()
    br = MetaDriveBarrier(7, 2, 5, 15, 2, 4.515, 1.852, 0.001, 0.1, 0.15, device, dtype)
    sol = Monitor(
        7,
        2,
        5,
        15,
        2,
        batch,
        ct,
        dy,
        br,
        torch.tensor([-5.0, -np.deg2rad(40.0)], device=device, dtype=dtype),
        torch.tensor([2.8, np.deg2rad(40.0)], device=device, dtype=dtype),
        dynamic_hidden="nouse",
        slack_weight=[1e3, 1e3],
        two_order_mode="none" if method == "gn" else method,
        ls_type=ls,
        qp_objective_scale=scale,
        device=device,
        dtype=dtype,
    )
    return sol


@torch.no_grad()
def residual(sol, x, params, z):
    sol._bsz = 1
    z = z.reshape(1, 16, -1)
    pm0, pm1, _ = sol._prepare_terms(z, params, (0, 1))
    sol._update_zero_order_term(z, x, pm0["dynamic"], pm0["barrier"])
    sol._update_one_order_term(z, pm1["cost"], pm1["dynamic"], pm1["barrier"])
    d, y, w = sol._solution
    stat = sol._pv[0] + sol._Av[0].T @ y[0] + sol._Gv[0].T @ w[0]
    err = [v.abs().max().item() for v in [sol._bv, (-sol._qv).relu(), stat, w * sol._qv, (-w).relu(), d]]
    sol._bsz = None
    return err
