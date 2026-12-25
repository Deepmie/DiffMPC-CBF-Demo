from .reference import speed_target
from metadrive.envs import MetaDriveEnv
from metadrive.component.vehicle.vehicle_type import BaseVehicle, DefaultVehicle
from metadrive.component.navigation_module.node_network_navigation import NodeNetworkNavigation
from metadrive.component.road_network.node_road_network import NodeRoadNetwork
from metadrive.component.lane.pg_lane import PGLane
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.geometry.base import BaseGeometry
from typing import List, Tuple, Union, Optional
import numpy as np
from numpy import ndarray


class EnvTransitor:
    def __init__(
            self,
            env: MetaDriveEnv,
            T: int,
            delta_t: float,
            vref: float,
            nobs: float,
            aref: float = 2.5,
        ):
        self._env = env
        self._T = T
        self._delta_t = delta_t
        self._vref = vref
        self._aref = aref
        self._nobs = nobs

    def _carriageway(self, lane: PGLane) -> BaseGeometry:
        start, end = lane.index[0], lane.index[1]
        parallel = self._env.engine.current_map.road_network.graph[start][end]
        return unary_union([item.shapely_polygon for item in parallel])

    def _reachable_speed_profile(self, v0: float, target=None) -> np.ndarray:
        t = np.arange(self._T + 1, dtype=float) * self._delta_t
        target = self._vref if target is None else target
        if v0 <= target:
            v = np.minimum(target, v0 + self._aref * t) # (T+1, )
        else:
            v = np.maximum(target, v0 - self._aref * t) # (T+1, )
        return np.maximum(v, 0.0) # (T+1, )

    def _inside(self, pavement: BaseGeometry, q: ndarray) -> bool:
        return pavement.covers(Point(float(q[0]), float(q[1])))
    
    def _clearance(
            self,
            pref: ndarray,
            psiref: ndarray,
            pavement: BaseGeometry,
            step=0.25,
            max_dist=40.0,
        ) -> Tuple[ndarray, ndarray]:
        left = np.array([-np.sin(psiref), np.cos(psiref)])
        def reach(direction: ndarray) -> float:
            dist = 0.0
            while dist + step <= max_dist:
                if not self._inside(pavement, pref + (dist + step) * direction):
                    break
                dist += step
            else:
                return dist
            lo, hi = dist, dist + step
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                if self._inside(pavement, pref + mid * direction):
                    lo = mid
                else:
                    hi = mid
            return lo
        return reach(left), reach(-left)

    def _route_lanes(self, vehicle: BaseVehicle) -> List[PGLane]:
        navi: NodeNetworkNavigation = vehicle.navigation
        network: NodeRoadNetwork = navi.map.road_network
        nodes = navi.checkpoints
        lane: PGLane = vehicle.lane
        start_i = navi._target_checkpoints_index[0]
        for i in range(len(nodes) - 1):
            if nodes[i] == lane.index[0] and nodes[i+1] == lane.index[1]:
                start_i = i
                break
        lanes: List[PGLane] = []
        prev = None
        for i in range(start_i, len(nodes) - 1):
            parallel = network.graph[nodes[i]][nodes[i + 1]]
            if prev is None:
                chosen = lane if lane in parallel else parallel[min(lane.index[-1], len(parallel) - 1)]
            else:
                linked = [c for c in parallel if prev.is_previous_lane_of(c)]
                same = [c for c in linked if c.index[-1] == prev.index[-1]]
                chosen = same[0] if same else (linked[0] if linked else parallel[min(prev.index[-1], len(parallel) - 1)])
            lanes.append(chosen)
            prev = chosen
        return lanes

    @staticmethod
    def _route_samples(lanes, start, distance):
        points = []
        idx = 0
        s = start
        for i in range(int(np.ceil(distance * 2)) + 1):
            while s > lanes[idx].length and idx + 1 < len(lanes):
                s -= lanes[idx].length
                idx += 1
            lane = lanes[idx]
            if s > lane.length:
                break
            points.append((i * .5, *lane.position(max(s, 0.), 0.), lane.heading_theta_at(max(s, 0.))))
            s += .5
        return np.asarray(points)

    def _path_planning(
            self,
            pref: ndarray,
            psiref: ndarray,
            nleft: ndarray,
            nright: ndarray,
            vref: ndarray,
            reachable: bool=True,
            traffic=None,
            mode: str="joint",
            headway: float=1.5,
            buffer: float=2.,
        ) -> Tuple[ndarray, ndarray, ndarray, ndarray, ndarray]:
        if mode not in ('base','speed','position','joint'):
            raise ValueError(f'Unknown reference mode {mode!r}')
        lanes = self._route_lanes(self._ego)
        s, _    = lanes[0].local_coordinates(self._ego.position)
        lane_i  = 0

        target = self._vref
        self.planner = dict(target=target, slot=-1, node=-1)
        if reachable and mode != 'base' and traffic is not None and traffic[4].any():
            distance = self._vref * (self._T*self._delta_t + headway) + buffer + 10.
            route = self._route_samples(lanes, s, distance)
            if len(route):
                target, self.planner = speed_target(route, traffic, self._delta_t, self._vref, headway, buffer)
        if reachable:
            vprof = self._reachable_speed_profile(float(self._ego.speed), target)
        else:
            vprof = np.full(self._T+1, self._vref, dtype=float)
            
        # Single-channel variants deliberately break position/speed consistency for ablations.
        speed = progress = vprof
        if reachable and mode == 'position':
            speed = self._reachable_speed_profile(float(self._ego.speed))
        if reachable and mode == 'speed':
            progress = self._reachable_speed_profile(float(self._ego.speed))
        for i in range(self._T + 1):
            lane = lanes[lane_i]
            while s > lane.length and lane_i + 1 < len(lanes):
                s -= lane.length
                lane_i += 1
                lane = lanes[lane_i]
            s_clip = min(max(s, 0.0), lane.length)
            pref[i] = lane.position(s_clip, 0.0)
            psiref[i, 0] = lane.heading_theta_at(s_clip)
            pavement = self._carriageway(lane)
            nleft[i, 0], nright[i, 0] = self._clearance(pref[i], psiref[i, 0], pavement)
            vref[i, 0] = speed[i]
            s += progress[i] * self._delta_t
        return pref, psiref, nleft, nright, vref

    def _predict_traffic_info(
            self,
            pos: ndarray,
            heading: ndarray,
            length: ndarray,
            width: ndarray,
            mask: ndarray,
            vid: ndarray,
        ) -> Tuple[ndarray, ndarray, ndarray, ndarray, Optional[ndarray]]:
        self._traffic = list(self._env.engine.traffic_manager.traffic_vehicles)
        self._traffic.sort(key=lambda v: np.linalg.norm(np.asarray(v.position) - np.asarray(self._ego.position)))
        chosen = self._traffic[:self._nobs]

        # default value far from ego
        pos[:]  = np.asarray(self._ego.position) + np.array([1.0e4, 0.0])
        heading[:] = 0.0
        mask[:] = 0.0
        vid[:] = ''

        for j, v in enumerate(chosen):
            length[j] = float(v.LENGTH); width[j] = float(v.WIDTH); mask[j] = 1.0
            lane = '-' if v.lane is None else str(tuple(v.lane.index))
            vid[j] = f'{v.name}|{lane}'
            # v's attr always None
            if v.lane is None or v.navigation is None:
                p = np.asarray(v.position, dtype=float)
                vel = np.asarray(v.velocity, dtype=float)
                for k in range(self._T + 1):
                    pos[k, j] = p + vel * (k * self._delta_t)
                continue
            lanes = self._route_lanes(v)
            long, lat = lanes[0].local_coordinates(v.position)
            for k in range(self._T + 1):
                s = long + float(v.speed) * k * self._delta_t
                lane_i = 0
                lane = lanes[lane_i]
                while s > lane.length and lane_i + 1 < len(lanes):
                    s -= lane.length
                    lane_i += 1
                    lane = lanes[lane_i]
                s_clip = min(max(s, 0.0), lane.length)
                pos[k, j] = lane.position(s_clip, lat)
                heading[k, j, 0] = lane.heading_theta_at(s_clip)
        return pos, heading, length, width, mask

    # after reset, before other methods.
    def init_object(self):
        self._ego: BaseVehicle = self._env.agent
        self._traffic: List[BaseVehicle] = list(self._env.engine.traffic_manager.traffic_vehicles)
        self._navi: NodeNetworkNavigation = self._ego.navigation
        self._network: NodeRoadNetwork = self._navi.map.road_network
