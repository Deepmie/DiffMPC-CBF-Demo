"""Re-use reference planning at recorded states, without executing the new actions."""
from inspect_runs import load
from drive.env import get_config
from drive.env.transitor import EnvTransitor
from metadrive import MetaDriveEnv
import numpy as np
import json


def generate():
    rows = load('base')
    env = MetaDriveEnv(get_config(1, 203, False))
    try:
        env.reset(seed=203)
        trans = EnvTransitor(env, 15, .1, 10., 3, 2.5)
        trans.init_object()
        result = {}
        for d in rows:
            k = d['k']
            if k >= 55:
                inputs = [
                    np.array(d[key], dtype=np.float32) for key in ('p', 'yaw', 'length', 'width', 'mask')
                ]
                inputs[1] = inputs[1][:, :, None]
                refs = []
                for mode in ['base', 'joint']:
                    values = [np.zeros(
                        (16, 2), np.float32)] + [np.zeros((16, 1), np.float32) for _ in range(4)]
                    p, h, l, r, v = trans._path_planning(*values, traffic=inputs, mode=mode, headway=1.5)
                    ref = dict(pref=p.tolist(),
                               psi=h[:, 0].tolist(),
                               vr=v[:, 0].tolist(),
                               left=l.tolist(),
                               right=r.tolist())
                    if mode == 'base':
                        assert all(ref[key] == d[key] for key in ref)
                    else:
                        result[k] = dict(**ref, planner=trans.planner)
                        if trans.planner['slot'] >= 0:
                            print(k, trans.planner['slot'], round(trans.planner['target'], 2),
                                  round(trans.planner['lat'], 2), round(v[-1, 0], 2))
            env.step(np.array(d['act'], dtype=np.float32))
            np.testing.assert_array_equal(env.agent.position, d['actual'][:2])
        with open('refs.json', 'w') as f:
            json.dump(result, f)
    finally:
        env.close()


if __name__ == '__main__':
    generate()
