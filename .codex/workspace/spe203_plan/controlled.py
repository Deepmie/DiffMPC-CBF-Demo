"""Compare changes in the reference at identical ego, traffic and warm starts."""
import json
import numpy as np
import torch
from probe import solve, evaluate, save, model
from geometry import separating_gap
from inspect_runs import load


def min_gap(path, d, j):
    return min(
        separating_gap(x, [*p[j], yaw[j]], d['length'][j], d['width'][j])
        for x, p, yaw in zip(path, d['p'], d['yaw']))


@torch.no_grad()
def run():
    base = load('base')
    with open('refs.json') as f:
        refs = json.load(f)
    truck, = set(base[-1]['contacts'][0][:2]).intersection(base[-1]['ids'])
    m = model(199)
    results = []
    for k in [94, 96, 98, 99, 100, 102, 104, 106, 110]:
        d = base[k]
        r = refs[str(k)]
        j = d['ids'].index(truck)
        assert r['planner']['slot'] == j
        cases = {
            'base': d,
            'speed': dict(d, vr=r['vr']),
            'position': dict(
                d,
                **r,
            ) | {
                'vr': d['vr']
            },
            'joint': dict(d, **r)
        }
        plans = {}
        for mode, case in cases.items():
            par, z, tau, info = solve(m, case)
            if mode == 'base':
                np.testing.assert_allclose(z[:, :6].cpu(), np.array(d['z'])[:, :6], atol=1e-6, rtol=0)
            plans[mode] = tau
            path = m._tensor(np.column_stack([case['pref'], case['psi'], case['vr']]))
            ref_h = m._barrier.forward(path[None], m.tcon(par['barrier'], 'full'))[0, :, j]
            out = evaluate(m, par, tau, j)
            trajectory = tau.cpu().numpy()
            row = dict(k=k,
                       mode=mode,
                       status=info['status'],
                       target=case['vr'][-1],
                       ref_hmin=float(ref_h.min()),
                       ref_gap=min_gap(path.cpu().numpy(), d, j),
                       plan_gap=min_gap(trajectory, d, j),
                       **out)
            # Score the same two control sequences against both objectives.
            if mode == 'base':
                base_params = par
                base_gamma = m._gamma.clone()
                base_brwt = m._brwt.clone()
            if mode == 'joint':
                old_on_new = evaluate(m, par, plans['base'], j)
                m._gamma, m._brwt = base_gamma, base_brwt
                new_on_old = evaluate(m, base_params, tau, j)
                row['other_total'] = old_on_new['total']
                results[-3]['other_total'] = new_on_old['total']
            row.setdefault('other_total', None)
            results.append(row)
            print(
                k, mode, info['status'],
                *(round(row[key], 3)
                  for key in ['acc', 'ref_hmin', 'hmin', 'slack_truck', 'tracking', 'penalty', 'total']))
    save('controlled', results)


if __name__ == '__main__':
    run()
