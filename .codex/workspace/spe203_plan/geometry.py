import numpy as np


def separating_gap(ego, obstacle, length=5.74, width=2.30):
    """Maximum signed interval gap on the four separating axes, in metres."""
    angles = np.array([ego[2], obstacle[2]])[:, None] + np.array([0., np.pi / 2])
    axes = np.stack([np.cos(angles), np.sin(angles)], axis=-1).reshape(4, 2)
    half = np.array([4.515, 1.852, length, width]) / 2
    gaps = np.abs(axes @ np.subtract(obstacle[:2], ego[:2])) - np.abs(axes @ axes.T) @ half
    return float(max(gaps))
