import unittest
from types import SimpleNamespace
import numpy as np
from drive.env.reference import speed_target
from drive.env.transitor import EnvTransitor


class ReferenceTest(unittest.TestCase):

    def setUp(self):
        arc = np.arange(0., 41., .5)
        self.route = np.column_stack([arc, arc, np.zeros_like(arc), np.zeros_like(arc)])
        self.pos = np.tile([[22., 0.]], (16, 1, 1))
        self.heading = np.zeros((16, 1, 1))
        self.mask = np.array([1.])
        self.data = (self.pos, self.heading, np.array([5.74]), np.array([2.30]), self.mask)

    def target(self):
        return speed_target(self.route, self.data, .1, 10.)[0]

    def test_stationary(self):
        self.assertAlmostEqual(self.target(), (22 - (5.74 + 4.515) / 2 - 2) / 3)

    def test_clear(self):
        self.mask[0] = 0
        self.assertEqual(self.target(), 10.)
        self.mask[0] = 1
        self.pos[..., 0] = -5.
        self.assertEqual(self.target(), 10.)
        self.pos[..., 0] = 10.
        self.pos[..., 1] = 3.5
        self.assertEqual(self.target(), 10.)

    def test_not_lead(self):
        self.heading[:] = np.pi / 2
        self.assertEqual(self.target(), 10.)
        self.heading[:] = 0.
        self.pos[:, :, 1] = 5.
        self.pos[-1, 0] = [5., 0.]
        self.assertEqual(self.target(), 10.)

    def test_arriving_lead(self):
        self.pos[:, :, 1] = 5.
        self.pos[-1, 0] = [19., 0.]
        self.assertLess(self.target(), 5.)
        self.pos[:, :, 0] = 35.
        self.assertLess(self.target(), 10.)
        self.pos[:, :, 0] = 40.
        self.assertEqual(self.target(), 10.)

    def test_headway(self):
        with self.assertRaises(ValueError):
            speed_target(self.route, self.data, .1, 10., 0.)

    def test_consistent_progress(self):
        lane = SimpleNamespace(length=100.,
                               local_coordinates=lambda p: (0., 0.),
                               position=lambda s, n: (s, n),
                               heading_theta_at=lambda s: 0.)
        trans = EnvTransitor(None, 15, .1, 10., 1, 2.5)
        trans._ego = SimpleNamespace(speed=10., position=np.zeros(2))
        trans._route_lanes = lambda ego: [lane]
        trans._carriageway = lambda l: None
        trans._clearance = lambda p, h, area: (1.75, 1.75)

        def plan(mode):
            arrays = [np.zeros((16, 2))] + [np.zeros((16, 1)) for _ in range(4)]
            p, h, l, r, v = trans._path_planning(*arrays, traffic=self.data, mode=mode)
            return p[:, 0], v[:, 0]

        x, v = plan('joint')
        np.testing.assert_allclose(np.diff(x), .1 * v[:-1])
        np.testing.assert_allclose(np.diff(v), -.25)
        base_x, base_v = plan('base')
        np.testing.assert_allclose(base_x, np.arange(16))
        np.testing.assert_allclose(base_v, 10.)
        np.testing.assert_allclose(plan('speed'), (base_x, v))
        np.testing.assert_allclose(plan('position'), (x, base_v))
        self.mask[0] = 0
        np.testing.assert_array_equal(plan('joint'), (base_x, base_v))


if __name__ == '__main__':
    unittest.main()
