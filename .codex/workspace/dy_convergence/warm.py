from evaluate import *
from verify import residual


@torch.no_grad()
def work(job):
    mode, s, k = job
    x, p, cache = torch.load(f"data/smoothnewtonactivesoc_{s}_{k}.pt", weights_only=True)
    sol = solver(mode)
    sol.calls = 0
    sol._zeta_cache.copy_(cache)
    params = SystemParams(p)
    z, status = sol(x, params)
    r = dict(seed=s, k=k, mode=mode, status=SQPStatus(status.item()).name, calls=sol.calls)
    if status.item() == 1:
        r["returned"] = residual(sol, x, params, z)
    return r


if __name__ == "__main__":
    with mp.get_context("fork").Pool(13) as pool, open("results/warm.ndjson", "w") as f:
        for row in pool.imap_unordered(
            work,
            [
                (m, s, k)
                for s in range(203, 208)
                for k in range(5, 116, 10)
                for m in ("base", "smoothnewtonactivesocchecked")
            ],
        ):
            print(json.dumps(row), file=f, flush=True)
