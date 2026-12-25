import csv, sys, json
from functools import lru_cache
from train import data

data = lru_cache(None)(data)
from residual import load, bicycle, torch, wrap
from pathlib import Path
from collections import Counter
from itertools import groupby


def save(filename, rows):
    with open(filename, 'w') as f:
        wr = csv.DictWriter(f, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)


def road(x, ref):
    px, py, h, _ = x.unbind(-1)
    rx, ry, phi, left, right = ref.unbind(-1)
    en = -(px - rx) * phi.sin() + (py - ry) * phi.cos()
    edge = 2.2575 * ((h - phi).sin().square() + .001).sqrt() + .926 * (
        (h - phi).cos().square() + .001).sqrt() + .15
    return torch.stack([left - en - edge, right + en - edge], -1)


def runone(path, kind, H):
    x, u, prev, y, ref = data(path)
    n = len(x) - H + 1
    s, p = x[:n], prev[:n]
    net = None if kind == 'base' else load(('multi' if kind == 'partial' else kind) + '.pt')
    for t in range(H):
        a = u[t:t + n]
        nxt = bicycle(s, a)
        if net is not None: nxt += net(s, a, p) * (.25 if kind == 'partial' else 1.)
        p, s = s, nxt
    target = y[H - 1:]
    e = s - target
    # Both measured and predicted endpoints use the same final logged road section.
    hdiff = road(s, ref[H - 1:]) - road(target, ref[H - 1:])
    return torch.stack([
        torch.linalg.norm(e[:, :2], dim=1),
        wrap(e[:, 2]).abs(), e[:, 3].abs(),
        hdiff.abs().amax(1),
        hdiff.amax(1)
    ], -1)


def stats(m):
    pos, yaw, speed, h, over = m.unbind(-1)
    return dict(n=len(pos),
                pos=float(pos.mean()),
                yaw=float(yaw.mean()),
                speed=float(speed.mean()),
                h_max_mae=float(h.mean()),
                over95=float(over.quantile(.95)),
                pos95=float(pos.quantile(.95)))


@torch.no_grad()
def evaluate():
    full, summary = [], []
    seeds = {
        202: '../road203/margin202',
        204: '../road203/margin204',
        205: 'base_205',
        206: 'base_206'
    }
    for H in (1, 5, 15):
        for kind in ('base', 'state', 'action', 'history', 'partial', 'multi'):
            samples = {}
            for seed, path in seeds.items():
                samples[seed] = m = runone(path, kind, H)
                full.append(dict(seed=seed, model=kind, H=H, **stats(m)))
            for group, ids in [('all', list(seeds)), ('new', [205, 206])]:
                s = stats(torch.cat([samples[i] for i in ids]))
                summary.append(dict(group=group, model=kind, H=H, **s))
                if group == 'all':
                    print(H, kind, s['n'],
                          *[round(s[k], 4) for k in ('pos', 'yaw', 'speed', 'h_max_mae', 'over95')])
    save('offline.csv', summary)
    save('by_seed.csv', full)


def pilot():
    rows = []
    for seed in (205, 206):
        for kind in ('base', 'residual', 'zero', 'partial', 'multi'):
            path = Path(f'{kind}_{seed}.jsonl')
            d = [json.loads(s) for s in path.read_text().splitlines()][:12]
            assert len(d) == 12
            stats = Counter(t['status'] for t in d)
            longest = max(
                (len(list(group))
                 for ok, group in groupby(d, lambda t: t['status'] == 'CONVERGED') if not ok),
                default=0)
            row = dict(seed=seed,
                       model=kind,
                       steps=len(d),
                       converged=stats['CONVERGED'],
                       max_iter=stats['MAX_ITERATIONS'],
                       failed=stats['FAILED'],
                       worst_streak=longest,
                       first_steer=d[0]['act'][0])
            print(row)
            rows.append(row)
    save('pilot.csv', rows)


if __name__ == '__main__':
    evaluate()
    if '--pilot' in sys.argv: pilot()
