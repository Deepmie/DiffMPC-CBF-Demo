"""Open-loop intervention with the same actuator conversion as env/worker.py."""
import csv
import json
import numpy as np
from drive.env import get_config
from metadrive import MetaDriveEnv


def run(env, trace, start):
    env.reset(seed=203)
    ego = env.agent
    worst = 0.
    output = {}
    for k in range(160):
        act = np.array(trace[k]['act'] if k < len(trace) else [0., 0.], dtype=np.float32)
        if k == start:
            output['v_init'] = ego.speed
        if k >= start:
            braking = -5. * ego.MASS * env.config['physics_world_step_size'] / (
                4. * ego.config['max_brake_force'])
            act[1] = np.clip(braking, -1., 0.)
        _, _, term, trunc, info = env.step(act)
        if k < start:
            worst = max(worst, float(np.linalg.norm(ego.position - trace[k]['actual'][:2])))
        if k == start:
            output['first_acc'] = (ego.speed - output['v_init']) / .1
        if k == 117:
            output['v_at_118'] = ego.speed
        if term or trunc:
            break
    assert worst == 0.
    return dict(start=start,
                replay_error=worst,
                steps=k + 1,
                crash=info['crash'],
                out=info['out_of_road'],
                v_final=ego.speed,
                **output)


if __name__ == '__main__':
    with open('original.jsonl') as f:
        trace = list(map(json.loads, f))
    with open('brake.csv', 'w') as f:
        for k in [96, 99, 102, 104, 106, 108, 110, 112, 114, 116]:
            env = MetaDriveEnv(get_config(1, 203, False))
            try:
                row = run(env, trace, k)
                if k == 96:
                    writer = csv.DictWriter(f,
                                            fieldnames=list(row) +
                                            ([] if 'v_at_118' in row else ['v_at_118']))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(row)
            finally:
                env.close()
