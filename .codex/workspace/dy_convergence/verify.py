"""Independent residual checks at the accepted iterate and at the returned QP-corrected solution."""

from evaluate import *
from holdout import other_frames
from unseen import unseen


@torch.no_grad()
def residual(sol, x, params, z):
    sol._bsz = 1
    z = z.reshape(1, 16, -1)
    pm0, pm1, _ = sol._prepare_terms(z, params, (0, 1))
    sol._update_zero_order_term(z, x, pm0["dynamic"], pm0["barrier"])
    sol._update_one_order_term(z, pm1["cost"], pm1["dynamic"], pm1["barrier"])
    d, y, w = sol._solution
    stat = sol._pv[0] + sol._Av[0].T @ y[0] + sol._Gv[0].T @ w[0]
    err = [v.abs().max().item() for v in [sol._bv, (-sol._qv).relu(), stat, w * sol._qv, (-w).relu(), d]]
    sol._bsz = None
    return err


@torch.no_grad()
def check(item):
    seed, k, x, p, _ = item
    sol = solver("smoothnewtonactivesoc" + suffix)
    sol.calls = 0
    params = SystemParams(p)
    z, st = sol(x, params)
    v = dict(seed=seed, k=k, code=st.item(), calls=sol.calls, restarted=sol.restarted.item())
    if st.item() == 1:
        v["iterate"] = residual(sol, x, params, sol._zeta)
        v["returned"] = residual(sol, x, params, z)
        assert max(v["iterate"]) < 1.0e-3
    return v


suffix = sys.argv[1] if len(sys.argv) > 1 else ""
if __name__ == "__main__":
    with mp.get_context("fork").Pool(14) as pool, open("results/verify" + suffix + ".ndjson", "w") as f:
        for row in pool.imap_unordered(check, list(cases()) + list(other_frames()) + list(unseen())):
            print(json.dumps(row), file=f, flush=True)
