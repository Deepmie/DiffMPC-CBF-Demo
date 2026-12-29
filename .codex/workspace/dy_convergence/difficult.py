from evaluate import *

targets = [(203, 60), (205, 135), (206, 55), (207, 80)]
items = [v for v in cases() if v[:2] in targets]


def test(pair):
    mode, (seed, k, x, p, cache) = pair
    sol = solver(mode)
    sol.calls = 0
    sol._max_iter_nums = 160
    calls = sol._forward
    with open(f"results/trace{mode}{seed}.txt", "w") as f:

        def record(*a, **kw):
            out = calls(*a, **kw)
            sl = sol._zeta[0, :, :]
            u = sl[:15, 7:9].abs().amin(dim=0)
            cn = sol._dvneq[0, :, :5]
            print(
                sol.calls,
                *[
                    "%.4g" % i
                    for i in [
                        sol.alpha,
                        sol._qp_regs[0],
                        *sol.stats,
                        sol.statidx,
                        sl[:, 9:].sum(),
                        cn.max(),
                        ((cn > 1e-2) & (cn < 999)).sum(),
                        *u,
                    ]
                ],
                file=f,
                flush=True,
            )
            return out

        sol._forward = record
        with torch.no_grad():
            z, status = sol(x, SystemParams(p))
        print(seed, k, SQPStatus(status.item()).name, sol.calls, sol.stats)


if __name__ == "__main__":
    with mp.get_context("fork").Pool(4) as pool:
        pool.map(test, [(sys.argv[1], v) for v in items])
