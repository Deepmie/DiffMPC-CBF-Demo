import json
from pathlib import Path
from residual import Correction, torch, bicycle, wrap

TRAIN = [
    '../spe203_restart/' + s
    for s in ('warm', 'cold', 'warm1', 'cold1', 'road30', 'road30_cold', 'mid', 'small', 'low')
]
TRAIN += ['../spe203_1e4/' + s for s in ('warm', 'cold', 'cold1', 'warm_scaled', 'cold_scaled')]
TRAIN += ['../road203/' + s for s in ('pos', 'margin', 'dyn', 'both')]


def data(path):
    rows = [json.loads(s) for s in Path(path + '.jsonl').read_text().splitlines()]
    assert rows[-1]['term'] or rows[-1]['trunc'] or len(rows) == 500
    if rows[-1]['crash']: rows.pop()  # no post-impact transitions

    def stack(key):
        return torch.tensor([r[key] for r in rows], dtype=torch.float64)

    x, y, u = stack('x'), stack('actual'), stack('z')[:, 0, 4:6]
    torch.testing.assert_close(y[:-1], x[1:], atol=2e-5, rtol=1e-6)
    assert torch.isfinite(u).all() and u[:, 1].abs().max() < .699
    prev = torch.cat([x[:1], x[:-1]])
    ref = torch.cat(
        [stack('pref')[:, 1],
         stack('psi')[:, 1:2],
         stack('left')[:, 1],
         stack('right')[:, 1]], 1)
    return x, u, prev, y, ref


def fit():
    sets = [data(n) for n in TRAIN]
    x, u, prev, y, _ = [torch.cat(ts) for ts in zip(*sets)]
    print('seed 203', len(sets), 'episodes', len(x), 'transitions')
    for kind in ('action', 'history', 'state'):
        torch.manual_seed(42)
        m = Correction(kind)
        opt = torch.optim.AdamW(m.parameters(), lr=.006)
        target = y - bicycle(x, u)
        target[:, 2] = wrap(target[:, 2])
        for k in range(480):
            opt.zero_grad()
            err = (m(x, u, prev) - target) / m.scale
            loss = torch.nn.functional.smooth_l1_loss(err, torch.zeros_like(err))
            loss.backward()
            opt.step()
        print(kind, float(loss.detach()))
        torch.save(m.state_dict(), kind + '.pt')


if __name__ == '__main__': fit()
