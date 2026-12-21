"""Speed target from predicted occupancy along the current route."""
import numpy as np


def speed_target(route, traffic, dt, cruise, headway=1.5, buffer=2.):
    """route rows contain arc length, x, y, heading. Return speed in m/s and diagnostics."""
    if not (np.isfinite(headway) and headway > 0 and np.isfinite(buffer) and buffer >= 0):
        raise ValueError("Expected a positive time headway and a nonnegative standstill gap")
    pos, yaw, length, width, mask = traffic
    empty = dict(slot=-1, node=-1, target=float(cruise))
    if not np.any(mask):
        return cruise, empty
    # Project each obstacle centre onto the closest route sample and its tangent.
    delta = pos[:, :, None, :] - route[None, None, :, 1:3]
    idx = np.square(delta).sum(-1).argmin(-1)
    ref = route[idx]
    c, s = np.cos(ref[..., 3]), np.sin(ref[..., 3])
    dx, dy = (pos - ref[..., 1:3]).transpose(2, 0, 1)
    arc = ref[..., 0] + dx * c + dy * s
    lat = dy * c - dx * s
    angle = yaw[..., 0] - ref[..., 3]
    ca, sa = np.abs(np.cos(angle)), np.abs(np.sin(angle))
    # Body size in metres matches the SPE model (length 4.515, width 1.852).
    half_s = (4.515 + length * ca + width * sa) / 2
    half_n = (1.852 + length * sa + width * ca) / 2
    conflict = ((np.cos(angle) >= .7) & (mask[None, :] > 0) & (arc > 0) & (arc <= route[-1, 0]) &
                (np.abs(lat) <= half_n + .3))
    times = dt * np.arange(len(pos))[:, None]
    # Cross traffic already behind the nominal ego at this time is not a lead vehicle.
    conflict &= arc >= times * cruise
    bound = (arc - half_s - buffer) / (times + headway)
    speeds = np.where(conflict, bound, np.inf)
    i, j = np.unravel_index(speeds.argmin(), speeds.shape)
    if speeds[i, j] >= cruise:
        return cruise, empty
    target = max(0., float(speeds[i, j]))
    return target, dict(slot=int(j),
                        node=int(i),
                        target=target,
                        arc=float(arc[i, j]),
                        lat=float(lat[i, j]),
                        gap=float(arc[i, j] - half_s[i, j]))
