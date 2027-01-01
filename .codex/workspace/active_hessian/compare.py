"""Matched offline SQP runs on frozen MetaDrive frames."""
import json
import sys
import multiprocessing as mp
from time import perf_counter

import torch
from probe import solver, SystemParams, residual


def scene(seed, frame, warm):
    if warm:
        return torch.load(f'../dy_convergence/data/smoothnewtonactivesoc_{seed}_{frame}.pt',
                          weights_only=True)
    frames = torch.load(f'../dy_convergence/data/idm_{seed}.pt', weights_only=True)
    _, x, p = next(row for row in frames if row[0] == frame)
    return x, p, None


def setup(seed, frame, warm, method, ls="active", scale=1.0):
    x, p, cache = scene(seed, frame, warm)
    sol = solver(method, ls, scale=scale)
    sol.calls = 0
    if cache is not None:
        sol._zeta_cache.copy_(cache)
    return sol, x, p


@torch.no_grad()
def run(case):
    seed, frame, warm, method, ls, scale = case
    sol, x, p = setup(*case)
    params = SystemParams(p)
    start = perf_counter()
    z, st = sol(x, params)
    elapsed = perf_counter() - start
    err = residual(sol, x, params, z)
    z = z.reshape(1, 16, 19)
    slack = torch.cat([z[0, :14, 9:14].flatten(), z[0, 0, 14:]])
    cost = sol._cost.get_cost(z[:, :, :9], sol._tcon(params.get('cost'), 'full')).sum()
    obj = cost + 1000 * (slack + 0.5 * slack.square()).sum()
    return dict(seed=seed,
                frame=frame,
                warm=warm,
                method=method, ls=ls, scale=scale, eligible=sol.eligible, trials=sol.trials, backtracks=sol.backtracks,
                status=st.item(),
                calls=sol.calls,
                seconds=elapsed,
                kkt=err if st.item() == 1 else None,
                u=z[0, 0, 7:9].tolist(),
                obj=obj.item(),
                slack=slack.max().item())


def cases():
    import numpy as np
    for seed in range(203, 213):
        frames = torch.load(f'../dy_convergence/data/idm_{seed}.pt', weights_only=True)
        for i in np.linspace(0, len(frames) - 1, 12).round().astype(int):
            yield seed, frames[i][0], False
        if seed < 208:
            for k in range(5, 116, 10):
                yield seed, k, True


def jobs():
    import random
    items = [(*c, method, ls, 1.) for c in cases()
             for method in ('gn', 'reduced') for ls in ('dynamics', 'active')]
    random.Random(42).shuffle(items)
    return items


if __name__ == '__main__':
    warmup = (203, 10, False, "reduced", "active", 1.)
    scaled = sys.argv[2:] == ['scaled']
    trials = jobs()
    path = 'results/paired.jsonl'
    if scaled:
        trials = [(*k[:-1], 10.) for k in trials if k[3] == 'reduced']
        path = 'results/scaled.jsonl'
    with mp.get_context("fork").Pool(int(sys.argv[1]), initializer=run, initargs=(warmup,)) as pool, open(path, 'w') as f:
        for row in pool.imap_unordered(run, trials):
            print(json.dumps(row), file=f, flush=True)
