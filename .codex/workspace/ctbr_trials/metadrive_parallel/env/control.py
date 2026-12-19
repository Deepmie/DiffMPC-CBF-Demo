"""Map requested longitudinal acceleration to MetaDrive's per-wheel inputs."""
import numpy as np


def acceleration_to_action(a, mass, engine_force, brake_force, physics_dt):
    # Bullet's non-reversing brake input is an impulse for one physics tick.
    if a < 0:
        return np.clip(mass * a * physics_dt / (4 * brake_force), -1., 0.)
    return np.clip(mass * a / (4 * engine_force), 0., 1.)
