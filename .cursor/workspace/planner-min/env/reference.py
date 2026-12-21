"""Occupancy-aware speed target on a fixed lane-center route."""
from typing import Optional, Tuple
import numpy as np
from numpy import ndarray


EGO_LENGTH = 4.515
EGO_WIDTH = 1.852


def _project_traffic(route: ndarray, traffic: Tuple[ndarray, ...]):
    pos, yaw, length, width, mask = traffic
    delta = pos[:, :, None, :] - route[None, None, :, 1:3]
    idx = np.square(delta).sum(-1).argmin(-1)
    ref = route[idx]
    c, s = np.cos(ref[..., 3]), np.sin(ref[..., 3])
    dx = pos[..., 0] - ref[..., 1]
    dy = pos[..., 1] - ref[..., 2]
    arc = ref[..., 0] + dx * c + dy * s
    lat = dy * c - dx * s
    angle = yaw[..., 0] - ref[..., 3]
    ca, sa = np.abs(np.cos(angle)), np.abs(np.sin(angle))
    half_s = 0.5 * (EGO_LENGTH + length * ca + width * sa)
    return arc, lat, half_s, mask, width


def speed_target(
        route: ndarray,
        traffic: Tuple[ndarray, ...],
        dt: float,
        cruise: float,
        headway: float = 1.5,
        buffer: float = 2.0,
        lat_margin: float = 0.4,
    ) -> Tuple[float, dict]:
    """Return a cruise-or-yield speed from predicted occupancy along the route."""
    if not (np.isfinite(headway) and headway > 0.0 and np.isfinite(buffer) and buffer >= 0.0):
        raise ValueError("Expected a positive time headway and a nonnegative standstill gap")
    empty = dict(slot=-1, node=-1, target=float(cruise), blocked=False)
    if route.size == 0 or not np.any(traffic[4]):
        return float(cruise), empty

    arc, lat, half_s, mask, width = _project_traffic(route, traffic)
    corridor = 0.5 * (EGO_WIDTH + width[None, :]) + lat_margin
    times = dt * np.arange(len(traffic[0]))[:, None]
    conflict = (
        (mask[None, :] > 0.0)
        & (np.abs(lat) <= corridor)
        & (arc > 0.0)
        & (arc <= route[-1, 0])
        & (arc >= times * cruise)
    )
    bound = (arc - half_s - buffer) / (times + headway)
    speeds = np.where(conflict, bound, np.inf)
    i, j = np.unravel_index(int(speeds.argmin()), speeds.shape)
    if not np.isfinite(speeds[i, j]) or speeds[i, j] >= cruise:
        return float(cruise), empty
    target = max(0.0, float(speeds[i, j]))
    return target, dict(
        slot=int(j),
        node=int(i),
        target=target,
        blocked=True,
        arc=float(arc[i, j]),
        lat=float(lat[i, j]),
        gap=float(arc[i, j] - half_s[i, j]),
    )
