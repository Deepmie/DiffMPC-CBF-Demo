"""Compare forecasts with measured trajectories, holding ego and warm start fixed."""
import json
import sys
import numpy as np
import torch
import original
import replay
from geometry import separating_gap
from probe import solve, evaluate, rollout, save


def load(name):
    with open(name + '.jsonl') as f:
        return [json.loads(line) for line in f]


def gap(tau, d, j):
    return min(
        separating_gap(x, [*p[j], yaw[j]], d['length'][j], d['width'][j])
        for x, p, yaw in zip(tau.cpu().numpy(), d['p'], d['yaw']))


@torch.no_grad()
def compare(name):
    rows = load(name)
    matched = set(rows[-1]['ids']).intersection(rows[-1]['contacts'][0][:2])
    truck, = matched
    assert rows[-1]['before'][truck][4] == 5.74
    slow = load('../spe203_review/slow')
    uid, = [i for i, v in slow[93]['before'].items() if v == rows[93]['before'][truck]]
    # Only the target truck is extended, by a matching non-contact trace.
    assert all(d['before'][truck] == s['before'][uid] for d, s in zip(rows[90:], slow[90:]))
    m = (original if name == 'original' else replay).model(199)
    data = []
    for k in [90, 93, 96, 99, 100, 101, 102, 103, 104, 105, 106, 108, 110, 112, 115, len(rows) - 1]:
        d = rows[k]
        slot = d['ids'].index(truck)
        truck_future = np.array([s['before'][uid][:3] for s in slow[k:k + 16]])
        p, yaw = np.array(d['p']), np.array(d['yaw'])
        err = np.linalg.norm(p[-1, slot] - truck_future[-1, :2])
        p[:, slot], yaw[:, slot] = truck_future[:, :2], truck_future[:, 2]
        cases = {'forecast': d, 'truck': dict(d, p=p, yaw=yaw)}
        if k + 15 < len(rows):
            actual = np.array([[r['before'][v][:3] for v in d['ids']] for r in rows[k:k + 16]])
            cases['all'] = dict(d, p=actual[:, :, :2], yaw=actual[:, :, 2])
        for mode, case in cases.items():
            par, plan, tau, info = solve(m, case)
            if mode == 'forecast':
                np.testing.assert_allclose(plan[:, :6].cpu().numpy(),
                                           np.array(d['z'])[:, :6],
                                           atol=1e-6,
                                           rtol=0.)

            def add(label, path, meta):
                stats = evaluate(m, par, path, slot)
                data.append(
                    dict(k=k,
                         mode=label,
                         err15=err,
                         **meta,
                         **stats,
                         min_gap=gap(path, case, slot),
                         gap_on_record=gap(path, cases['truck'], slot)))

            add(mode, tau, info)
            if mode != 'forecast':
                for a in [-1., -2., -3., -4., -5.]:
                    u = tau[:-1, 4:6].clone()
                    u[:, 0] = a
                    path = rollout(m, par, m._tensor(d['x']), u)
                    add(mode + str(a), path, dict(status='candidate', dyn_error=0.))
            out = data[-6] if mode != 'forecast' else data[-1]
            print(
                k, mode, info['status'],
                *(round(out[key], 4)
                  for key in ['err15', 'acc', 'hmin', 'slack_truck', 'road_min', 'gap_on_record']))
    save(name + '_compare', data)


if __name__ == '__main__':
    compare(sys.argv[1])
