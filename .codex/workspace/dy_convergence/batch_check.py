from evaluate import *


def build(items, dev):
    x = torch.cat([r[2] for r in items]).to(dev)
    p = {
        key: {k: (torch.cat([r[3][key][k][0] for r in items]).to(dev), 0) for k in fields}
        for key, fields in items[0][3].items()
    }
    return x, SystemParams(p)


def run(dev):
    samples = list(cases())
    sol = solver("smoothnewtonactivesocchecked", batch=5, dev=dev)
    sol.train()
    sol._dynamic.eval()
    losses = []
    for indices, env_ids in [([0, 13, 27, 39, 50], [0, 1, 2, 3, 4]), ([1, 28, 51], [0, 2, 4])]:
        items = [samples[i] for i in indices]
        x, par = build(items, dev)
        sol.calls = 0
        z, code = sol(x, par, np.array(env_ids))
        keep = code == 1
        print(dev, code.tolist(), sol.calls, z[:, 7:9].tolist(), flush=True)
        assert keep.any() and torch.isfinite(z).all()
        xs = z.reshape(len(indices), 16, -1)[:, :, :7]
        losses.append((xs[keep, :, 0:2] - par.getps("cost")["pref"][keep]).square().mean())
    sum(losses).backward()
    for m in [sol._cost, sol._barrier]:
        val = torch.cat([v.grad.flatten() for v in m.parameters() if v.grad is not None]).norm()
        print(type(m).__name__, val.item())
        assert val.isfinite() and val > 0
    assert all(v.grad is None for v in sol._dynamic.parameters())


if __name__ == "__main__":
    run(sys.argv[1])
