"""GPU batch sanity and timing with current solver derivatives and active.patch."""
import json
import sys
from time import perf_counter

import torch

from compare import cases, scene, solver, SystemParams


def batch(keys, dev):
    items = [scene(*k) for k in keys]
    x = torch.cat([r[0] for r in items]).to(dev)
    p = {
        key: {k: (torch.cat([r[1][key][k][0] for r in items]).to(dev), 0) for k in fields}
        for key, fields in items[0][1].items()
    }
    cache = torch.cat([r[2] for r in items]).to(dev) if keys[0][-1] else None
    return x, SystemParams(p), cache


def evaluate(keys, ls, dev, fast, grad=False):
    x, p, cache = batch(keys, dev)
    sol = solver('reduced', ls, 5, dev)
    sol.fast = fast
    if cache is not None:
        sol._zeta_cache.copy_(cache)
    torch.cuda.synchronize(dev)
    start = perf_counter()
    with torch.set_grad_enabled(grad):
        z, status = sol(x, p)
    torch.cuda.synchronize(dev)
    elapsed = perf_counter() - start
    if grad:
        z[status == 1, 7:9].sum().backward()
        assert all(q.grad is not None and q.grad.isfinite().all() for q in sol.parameters() if q.requires_grad)
    assert z.isfinite().all()
    ok = status == 1
    d, y, w = sol._solution
    stat = sol._pv + (sol._Av.mT @ y.unsqueeze(-1)).squeeze(-1) + (sol._Gv.mT @ w.unsqueeze(-1)).squeeze(-1)
    err = torch.stack([v.abs().amax(1) for v in
                       (sol._bv, (-sol._qv).relu(), stat, w * sol._qv, (-w).relu(), d)], 1)
    assert (err[ok] < 1e-3).all()
    return dict(keys=keys, ls=ls, fast=fast, calls=sol.calls, seconds=elapsed, status=status.tolist(),
                u=z[:, 7:9].tolist(), max_kkt=err[ok].max().item() if ok.any() else None)


if __name__ == '__main__':
    dev, fast = sys.argv[1], bool(int(sys.argv[2]))
    data = list(cases())
    batches = []
    for warm, first in [(False, 203), (True, 203), (False, 208)]:
        groups = [[k for k in data if k[0] == seed and k[2] == warm] for seed in range(first, first+5)]
        batches.extend(zip(*groups))
    print('warmup + finite gradients', evaluate(batches[0], 'active', dev, fast, grad=True), flush=True)
    start = int(sys.argv[3]) if len(sys.argv) >= 4 else 0
    stop = int(sys.argv[4]) if len(sys.argv) >= 5 else len(batches)
    suffix = f'_{start}' if start else ''
    with open(f'results/batch_{int(fast)}{suffix}.jsonl', 'w') as f:
        for i, keys in enumerate(batches[start:stop], start):
            for ls in ('dynamics', 'active')[::1 if i % 2 else -1]:
                print(json.dumps(evaluate(keys, ls, dev, fast)), file=f, flush=True)
