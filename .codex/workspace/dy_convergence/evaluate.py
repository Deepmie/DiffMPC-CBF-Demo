from probe import *
import multiprocessing as mp, json, os, traceback


def cases():
    for seed in range(203, 208):
        data = torch.load(f"data/idm_{seed}.pt", weights_only=True)
        for i in np.linspace(0, len(data) - 1, 12).round().astype(int):
            k, x, p = data[i]
            yield seed, k, x, p, None


@torch.no_grad()
def trial(item):
    mode, (seed, k, x, p, cache) = item
    try:
        sol = solver(mode)
        if cache is not None:
            sol._zeta_cache.copy_(cache)
        sol.calls = 0
        t = time.perf_counter()
        z, status = sol(x, SystemParams(p))
        return dict(
            seed=seed,
            k=k,
            status=SQPStatus(status.item()).name,
            calls=sol.calls,
            stats=sol.stats,
            idx=sol.statidx,
            alpha=sol.alpha,
            u=z[0, 7:9].tolist(),
            seconds=time.perf_counter() - t,
        )
    except Exception:
        traceback.print_exc()
        return dict(seed=seed, k=k, status="EXCEPTION")


def evaluate(mode, items, workers):
    with mp.get_context("fork").Pool(workers) as pool, open(f"results/{mode}.jsonl", "w") as f:
        for row in pool.imap_unordered(trial, [(mode, e) for e in items]):
            print(json.dumps(row), file=f, flush=True)


if __name__ == "__main__":
    evaluate(sys.argv[1], list(cases()), int(sys.argv[2]))
