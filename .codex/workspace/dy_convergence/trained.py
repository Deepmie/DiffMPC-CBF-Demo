"""Replay on disjoint seeds with current learned cost and gamma."""

from unseen import *
from verify import residual


@torch.no_grad()
def run(item):
    mode, (seed, k, x, p, _) = item
    sol = solver(mode)
    sol.load_state_dict(snapshot["state_dict"])
    sol.calls = 0
    params = SystemParams(p)
    z, st = sol(x, params)
    r = dict(
        seed=seed,
        k=k,
        mode=mode,
        epoch=snapshot["epoch"],
        calls=sol.calls,
        status=SQPStatus(st.item()).name,
    )
    if st.item() == 1:
        r["returned"] = residual(sol, x, params, z)
    return r


if __name__ == "__main__":
    snapshot = torch.load("../../../log/ct-br-mle/ckpt/latest.pt", weights_only=True, map_location="cpu")
    inputs = [(mode, item) for item in unseen() for mode in ["base", "smoothnewtonactivesocchecked"]]
    with mp.get_context("fork").Pool(16) as pool, open("results/trained.ndjson", "w") as f:
        for r in pool.imap_unordered(run, inputs):
            print(json.dumps(r), file=f, flush=True)
