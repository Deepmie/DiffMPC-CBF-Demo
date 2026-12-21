"""Play each plan in MetaDrive starting at the identical recorded k=104 state."""
import json
import numpy as np
from drive.env import get_config
from metadrive import MetaDriveEnv


def run(d, controls):
    env = MetaDriveEnv(get_config(1, 203, False))
    try:
        env.reset(seed=203)
        ego = env.agent
        for row in d[:104]:
            env.step(np.array(row['act'], dtype=np.float32))
            np.testing.assert_array_equal(ego.position, row['actual'][:2])
        for t, (a, delta) in enumerate(controls):
            rate = ego.MASS * a / 4.
            throttle = rate / ego.config['max_engine_force'] if a >= 0 else rate * env.config[
                'physics_world_step_size'] / ego.config['max_brake_force']
            action = np.array([delta / np.deg2rad(ego.max_steering), throttle], dtype=np.float32)
            _, _, term, trunc, info = env.step(np.clip(action, -1., 1.))
            if term or trunc:
                break
        return dict(steps=105 + t,
                    crash=bool(info['crash']),
                    out=bool(info['out_of_road']),
                    v=float(ego.speed))
    finally:
        env.close()


if __name__ == '__main__':
    with open('original.jsonl') as f:
        d = list(map(json.loads, f))
    with open('witness104.json') as f:
        plans = json.load(f)
    results = {key: run(d, value['controls']) for key, value in plans.items()}
    print(results)
    with open('apply_plan.json', 'w') as f:
        json.dump(results, f, indent=2)
