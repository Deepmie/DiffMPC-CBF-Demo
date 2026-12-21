import unittest
from types import SimpleNamespace
import numpy as np

from env.reference import speed_target
from env.transitor import EnvTransitor


def straight_route(length=40.0, step=0.5):
    arc = np.arange(0.0, length + step, step)
    return np.column_stack([arc, arc, np.zeros_like(arc), np.zeros_like(arc)])


def traffic_box(pos, heading, length, width, T=15):
    pos_arr = np.tile(np.asarray(pos, dtype=float), (T + 1, 1, 1))
    yaw = np.full((T + 1, 1, 1), heading, dtype=float)
    return pos_arr, yaw, np.array([length]), np.array([width]), np.array([1.0])


class ReferenceTest(unittest.TestCase):
    def test_stationary_lead(self):
        route = straight_route()
        traffic = traffic_box([22.0, 0.0], 0.0, 5.74, 2.30)
        target, info = speed_target(route, traffic, 0.1, 10.0)
        self.assertTrue(info["blocked"])
        self.assertLess(target, 10.0)
        self.assertGreaterEqual(target, 0.0)

    def test_clear_and_side_vehicle(self):
        route = straight_route()
        traffic = traffic_box([10.0, 3.5], 0.0, 4.5, 1.8)
        target, info = speed_target(route, traffic, 0.1, 10.0)
        self.assertFalse(info["blocked"])
        self.assertEqual(target, 10.0)
        traffic = traffic_box([10.0, 3.08], 4.17, 4.60, 1.85)
        target, info = speed_target(route, traffic, 0.1, 10.0)
        self.assertFalse(info["blocked"])
        self.assertEqual(target, 10.0)

    def test_behind_vehicle_ignored(self):
        route = straight_route()
        traffic = traffic_box([-8.0, 0.0], 0.0, 4.5, 1.8)
        target, info = speed_target(route, traffic, 0.1, 10.0)
        self.assertFalse(info["blocked"])
        self.assertEqual(target, 10.0)

    def test_crossing_center_in_lane(self):
        route = straight_route()
        T = 15
        pos = np.zeros((T + 1, 1, 2))
        yaw = np.full((T + 1, 1, 1), np.pi / 2)
        for k in range(T + 1):
            pos[k, 0] = [12.0, 0.0] if 6 <= k <= 9 else [12.0, 6.0]
        traffic = (pos, yaw, np.array([4.5]), np.array([1.8]), np.array([1.0]))
        target, info = speed_target(route, traffic, 0.1, 10.0)
        self.assertTrue(info["blocked"])
        self.assertLess(target, 10.0)

    def test_consistent_sampling(self):
        lane = SimpleNamespace(
            length=100.0,
            local_coordinates=lambda p: (0.0, 0.0),
            position=lambda s, n: (s, n),
            heading_theta_at=lambda s: 0.0,
        )
        trans = EnvTransitor(None, 15, 0.1, 10.0, 1, 2.5, 4.5)
        trans._ego = SimpleNamespace(speed=10.0, position=np.zeros(2))
        trans._route_lanes = lambda ego: [lane]
        trans._carriageway = lambda lane: None
        trans._clearance = lambda p, h, area: (1.75, 1.75)
        traffic = traffic_box([22.0, 0.0], 0.0, 5.74, 2.30)
        arrays = [np.zeros((16, 2))] + [np.zeros((16, 1)) for _ in range(4)]
        pref, _, _, _, vref = trans._path_planning(*arrays, traffic=traffic)
        np.testing.assert_allclose(np.diff(pref[:, 0]), 0.1 * vref[:-1, 0])
        self.assertLess(vref[-1, 0], 10.0)
        self.assertLess(pref[-1, 0], 15.0)


if __name__ == "__main__":
    unittest.main()
