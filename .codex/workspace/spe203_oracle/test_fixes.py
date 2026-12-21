import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import torch
from drive.env.transitor import EnvTransitor
from drive.system import MetaDriveBarrier
from drive.trainer import Trainer
from diffmpc_cbf_cp import SQPStatus
from geometry import separating_gap
from contact import ellipse


class Fixes(unittest.TestCase):

    def barrier(self, T, dt):
        return MetaDriveBarrier(4,
                                2,
                                5,
                                T,
                                2,
                                4.515,
                                1.852,
                                .001,
                                torch.device('cpu'),
                                torch.float64,
                                delta_t=dt)

    def context(self, dt, speeds, angle=0., mask=None):
        T = len(speeds)
        bar = self.barrier(T, dt)
        ctx = []
        bar.vhgm_net.register_forward_pre_hook(lambda module, args: ctx.append(args[0]))
        direction = torch.tensor([math.cos(angle), math.sin(angle)], dtype=torch.float64)
        x = torch.zeros(1, T, 4, dtype=torch.float64)
        x[0, :, :2] = torch.arange(T, dtype=x.dtype)[:, None] * dt * 8 * direction
        x[0, :, 2:] = torch.tensor([angle, 8.], dtype=x.dtype)
        p = x.new_zeros(1, T + 1, 3, 2)
        p[0, :, 0] = x.new_tensor(20 + np.r_[0, np.cumsum(speeds)] * dt)[:, None] * direction
        p[0, :, 1] = p[0, :, 0]
        p[0, :T, 2] = x[0, :, :2]
        params = dict(t=torch.arange(T),
                      pvc=p,
                      psivc=x.new_full((1, T + 1, 3, 1), angle),
                      lenvc=x.new_full((1, 3), 4.),
                      widvc=x.new_full((1, 3), 2.),
                      maskvc=None if mask is None else x.new_tensor([mask]),
                      pref=x.new_zeros(1, T + 1, 2),
                      psiref=x.new_zeros(1, T + 1, 1),
                      nleft=x.new_ones(1, T + 1, 1),
                      nright=x.new_ones(1, T + 1, 1))
        gamma = bar._get_gamma(x, params)
        self.assertEqual(tuple(gamma.shape), (1, T, 5, 2))
        self.assertTrue(torch.isfinite(ctx[0]).all())
        gamma.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in bar.parameters()))
        return ctx[0][0]

    def test_equal_speed_single_interval(self):
        c = self.context(.1, [8.])
        torch.testing.assert_close(c[0, 0, [3, 5, 6]], c.new_zeros(3))

    def test_relative_velocity_final_interval_and_rotation(self):
        for dt in [.1, .2]:
            for angle in [0., 1.3]:
                c = self.context(dt, [8., 3., 12.], angle)
                expected = c.new_tensor([0., -5., 4.])
                torch.testing.assert_close(c[:, 0, 3] * 20., expected)
                torch.testing.assert_close(c[:, 0, 5] * 5., expected)
                torch.testing.assert_close(c[:, 0, 6], torch.zeros_like(expected))

    def test_mask_and_zero_range(self):
        c = self.context(.1, [1., 2.], mask=[1., 0., 1.])
        self.assertTrue((c[:, 1, [3, 5, 6, 9]] == 0.).all())
        self.assertTrue((c[:, 2, 3] == 0.).all())

    def test_invalid_dt(self):
        for dt in [0., -1., float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                self.barrier(2, dt)

    def test_missing_navigation(self):
        other = SimpleNamespace(lane=None,
                                navigation=None,
                                position=[2., 4.],
                                velocity=[0., 2.],
                                heading_theta=1.5,
                                LENGTH=4.,
                                WIDTH=2.,
                                name='v')
        env = Mock()
        env.engine.traffic_manager.traffic_vehicles = [other]
        trans = EnvTransitor(env, 2, .2, 10., 1)
        trans._ego = SimpleNamespace(position=[0., 0.])
        p, h, *_ = trans._predict_traffic_info(np.zeros((3, 1, 2)), np.zeros((3, 1, 1)), np.zeros(1),
                                               np.zeros(1), np.zeros(1), np.empty(1, dtype='U8'))
        np.testing.assert_allclose(p[:, 0, 1], [4., 4.4, 4.8])
        np.testing.assert_allclose(h, 1.5)

    def test_all_invalid_no_optimizer_step(self):
        from unittest.mock import patch
        trainer = Trainer.__new__(Trainer)
        m = Mock()
        m._ones = torch.ones
        m._tensor = torch.as_tensor
        m._cost = torch.nn.Linear(1, 1)
        m._barrier = torch.nn.Linear(1, 1)
        m.forward.return_value = (torch.zeros(1, 256), torch.tensor([SQPStatus.MAX_ITERATIONS.value]))
        m._barrier.forward = Mock(return_value=torch.ones(1, 16, 5))
        env = Mock()
        env.recv_step.return_value = ([0], None, None, torch.tensor([True]), torch.tensor([False]), [
            dict(arrive_dest=False,
                 crash=True,
                 crash_vehicle=True,
                 out_of_road=False,
                 route_completion=.4)
        ])
        env.recv_transitor.return_value = [torch.zeros(1, 16, 1)] * 10
        env.recv_egostate.return_value = torch.zeros(1, 4)
        trainer.__dict__.update(_mpc=m,
                                _env=env,
                                _T=15,
                                _loss_weight=[1., .5, .5],
                                _lr=.001,
                                _N=1,
                                _num_epoch=1,
                                _seed=203,
                                _bsz=1,
                                _gamma=.2,
                                _nv=16,
                                _vardim=256,
                                _nx=4,
                                _ntau=6,
                                _writer=Mock(),
                                _write_log=Mock(),
                                save_ckpt=Mock())
        with patch.object(torch.optim.Adam, 'step') as opt:
            trainer.train()
            opt.assert_not_called()
        trainer._writer.add_scalar.assert_called_once_with('train/valid_steps', 0, 0)
        self.assertEqual(trainer.save_ckpt.call_count, 1)
        self.assertEqual(trainer.save_ckpt.call_args.kwargs, {'path': 'latest.pt'})

    def test_ellipse_can_miss_a_corner(self):
        ego = [0., 0., 0.]
        truck = [4.1, 1.66, 0.]
        self.assertGreater(ellipse(ego, truck, 5.74, 2.3), 0)
        self.assertLess(separating_gap(ego, truck), 0)


if __name__ == '__main__':
    unittest.main()
