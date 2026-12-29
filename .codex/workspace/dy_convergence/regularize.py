from retry import *


@torch.no_grad()
def test(item):
    (s, k, x, p, c), reg = item
    sol = solver("smoothnewtonactivesocchecked")
    if c is not None:
        sol._zeta_cache.copy_(c)
    sol.calls = 0
    sol._qp_reg_init = reg
    z, st = sol(x, SystemParams(p))
    return s, k, "idm" if c is None else "mpc", reg, SQPStatus(st.item()).name, sol.calls, sol.stats


if __name__ == "__main__":
    with mp.get_context("fork").Pool(10) as pool:
        for r in pool.imap_unordered(
            test, [(item, reg) for item in retry_cases() for reg in [1.0e-4, 1.0e-3, 0.01, 0.1, 1, 10]]
        ):
            print(*r, flush=True)
