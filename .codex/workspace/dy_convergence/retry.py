from evaluate import *


def retry_cases():
    for s in range(203, 208):
        for line in open(f"results/active{s}.txt"):
            words = line.split()
            if not words[0].isdigit() or words[7] == "CONVERGED":
                continue
            k = int(words[0])
            x, p, c = torch.load(f"data/smoothnewtonactivesoc_{s}_{k}.pt", weights_only=True)
            yield s, k, x, p, c
    data = torch.load("data/idm_206.pt", weights_only=True)
    k, x, p = next(item for item in data if item[0] == 135)
    yield 206, k, x, p, None


@torch.no_grad()
def recheck(arg):
    (s, k, x, p, c), fac, it = arg
    sol = solver("smoothnewtonactivesoc")
    sol._qp_objective_scale = fac
    sol._qp_config = [dict(eps=1.0e-6, maxIter=it)]
    sol.calls = 0
    if c is not None:
        sol._zeta_cache.copy_(c)
    z, st = sol(x, SystemParams(p))
    return (
        s,
        k,
        "closed" if c is not None else "IDM",
        fac,
        it,
        SQPStatus(st.item()).name,
        sol.calls,
        sol.stats,
    )


if __name__ == "__main__":
    with mp.get_context("fork").Pool(10) as pool:
        for r in pool.imap_unordered(
            recheck,
            [
                (item, fac, it)
                for item in retry_cases()
                for fac, it in [(10, 40), (10, 80), (100, 40), (1000, 40), (100, 80)]
            ],
        ):
            print(*r, flush=True)
