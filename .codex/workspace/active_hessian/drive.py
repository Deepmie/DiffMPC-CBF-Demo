"""Single-environment rollouts. Each arm uses only its own MPC cache and actions."""
import json
import sys
import time
import numpy as np
import torch
from exp.env import get_config
from exp.env.transitor import EnvTransitor
from metadrive import MetaDriveEnv
from probe import solver, SystemParams, residual


def scene(tr, prev):
    ego = tr._ego
    psi = ego.heading_theta
    vx, vy = ego.velocity
    x = torch.tensor(
        [
            [
                *ego.position,
                psi,
                ego.speed,
                -np.sin(psi) * vx + np.cos(psi) * vy,
                ego.body.getAngularVelocity()[2],
                prev,
            ]
        ],
        dtype=torch.float64,
    )

    def z(*s):
        return np.zeros(s, np.float32)

    ref = tr._path_planning(z(16, 2), *[z(16, 1) for _ in range(4)])
    traf = tr._predict_traffic_info(z(16, 3, 2), z(16, 3, 1), z(3), z(3), z(3), np.empty(3, dtype="U80"))
    p = {
        k: (torch.tensor(v[None], dtype=x.dtype), 0)
        for k, v in zip("pref psiref nleft nright vref pvc psivc lenvc widvc maskvc".split(), ref + traf)
    }
    return x, dict(
        cost={k: p[k] for k in ["pref", "psiref", "vref"]}, barrier={k: p[k] for k in p if k != "vref"}
    )


def act(env, a, d):
    ego = env.agent
    return np.clip(
        [
            d / np.deg2rad(ego.max_steering),
            ego.MASS
            * a
            / 4
            * (
                1 / ego.config["max_engine_force"]
                if a >= 0
                else env.config["physics_world_step_size"] / ego.config["max_brake_force"]
            ),
        ],
        -1,
        1,
    ).astype(np.float32)


@torch.no_grad()
def drive(ls, seed, scale=1., budget=500, trace=False):
    env = MetaDriveEnv(get_config(5, 203, False))
    try:
        env.reset(seed=seed)
        tr = EnvTransitor(env, 15, 0.1, 10.0, 3, 2.5)
        tr.init_object()
        sol = solver('reduced', ls, scale=scale)
        prev = 0.
        tag = 'scale10_' if scale == 10 else ''
        path = f'results/{tag}{ls}_{seed}.jsonl'
        if trace:
            with open(path) as source:
                previous = list(map(json.loads, source))
            path = path.replace('results/', 'results/trace_')
        with open(path, 'w') as f:
            for k in range(budget):
                x, p = scene(tr, prev)
                sol.calls = sol.trials = sol.backtracks = sol.eligible = 0
                params = SystemParams(p)
                start = time.perf_counter()
                z, st = sol(x, params)
                elapsed = time.perf_counter() - start
                a, prev = z[0, 7:9].tolist()
                err = residual(sol, x, params, z) if st.item() == 1 else None
                _, _, term, trunc, info = env.step(act(env, a, prev))
                row = dict(seed=seed, ls=ls, frame=k, status=st.item(), u=[a, prev],
                           kkt=err, calls=sol.calls, trials=sol.trials, eligible=sol.eligible,
                           backtracks=sol.backtracks, seconds=elapsed,
                           progress=float(info['route_completion']), arrive=bool(info['arrive_dest']),
                           out=bool(info['out_of_road']), crash=bool(info['crash_vehicle']))
                if trace:
                    ref = previous[k]
                    assert all(row[j] == ref[j] for j in ('u', 'status', 'progress', 'crash', 'out'))
                    zz = z.reshape(1, 16, 19)
                    h = sol._barrier(zz[:, :, :7], sol._tcon(params['barrier'], 'full'))[0]
                    slack = torch.cat((zz[0, :14, 9:14], zz[0, 0:1, 14:]), 0)
                    row.update(h0=h[0].tolist(), h1=h[1].tolist(),
                               slack_max=slack.amax(0).tolist(), mask=params.getps('barrier')['maskvc'][0].tolist())
                print(json.dumps(row), file=f, flush=True)
                if term or trunc:
                    if trace:
                        assert len(previous) == k + 1
                    break
    finally:
        env.close()


if __name__ == '__main__':
    drive(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 1.)
