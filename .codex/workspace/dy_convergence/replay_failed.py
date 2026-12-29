from retry import *
from verify import residual


@torch.no_grad()
def check_failure(item):
    s, k, x, p, cache = item
    sol = solver("smoothnewtonactivesoccheckedrestart")
    sol.calls = 0
    sol._zeta_cache.copy_(cache)
    params = SystemParams(p)
    z, status = sol(x, params)
    return dict(
        seed=s,
        k=k,
        status=SQPStatus(status.item()).name,
        calls=sol.calls,
        restart=sol.restarted.item(),
        returned=residual(sol, x, params, z) if status.item() == 1 else None,
    )


if __name__ == "__main__":
    with mp.get_context("fork").Pool(4) as pool:
        for r in pool.imap_unordered(check_failure, [v for v in retry_cases() if v[-1] is not None]):
            print(json.dumps(r), flush=True)
