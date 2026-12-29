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


def setup(seed, frame, warm, method):
    x, p, cache = scene(seed, frame, warm)
    sol = solver()
    sol.gn = method == 'gn'
    sol.calls = 0
    if cache is not None:
        sol._zeta_cache.copy_(cache)
    return sol, x, p


@torch.no_grad()
def run(case):
    seed, frame, warm, method = case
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
                method=method,
                status=st.item(),
                calls=sol.calls,
                seconds=elapsed,
                kkt=err if st.item() == 1 else None,
                u=z[0, 0, 7:9].tolist(),
                obj=obj.item(),
                slack=slack.max().item())


def cases(group="all"):
    if group in ("base", "all"):
        for warm, frame in [(True, 25), (False, 10), (True, 65), (False, 30), (True, 105)]:
            for seed in range(203, 208 if warm else 213):
                for method in ("reduced", "gn"):
                    yield seed, frame, warm, method
    if group in ("late", "all"):
        for seed in range(203, 213):
            frames = torch.load(f"../dy_convergence/data/idm_{seed}.pt", weights_only=True)
            k = frames[round(2 * (len(frames) - 1) / 3)][0]
            for method in ("reduced", "gn"):
                yield seed, k, False, method


if __name__ == "__main__":
    group = sys.argv[1] if len(sys.argv) > 1 else "base"
    assert group in ("late", "base")
    path = "results/forward" + ("_late" if group == "late" else "") + ".jsonl"
    with mp.get_context("fork").Pool(2) as pool, open(path, "w") as f:
        for row in pool.imap_unordered(run, cases(group)):
            print(json.dumps(row), file=f, flush=True)
