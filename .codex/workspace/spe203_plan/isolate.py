"""Only update the cost references, locking ALL barrier inputs to the baseline."""
import json
import numpy as np
import torch
from probe import model, params, evaluate, rollout, save, SQPStatus
from inspect_runs import load


@torch.no_grad()
def run():
    m = model(199)
    base = load('base')
    with open('refs.json') as f:
        refs = json.load(f)
    rows = []
    for k in [99, 102, 104]:
        d = base[k]
        new = refs[str(k)]
        j = new['planner']['slot']
        paths = {}
        for mode, keys in [('base', []), ('speed', ['vr']), ('position', ['pref', 'psi']),
                           ('joint', ['pref', 'psi', 'vr'])]:
            par = params(m, d)
            for key in keys:
                field = {'vr': 'vref', 'pref': 'pref', 'psi': 'psiref'}[key]
                par['cost'][0][field] = m._tensor(new[key]).reshape_as(par['cost'][0][field])
            m.reset()
            m._zeta[0].copy_(m._tensor(d['warm']))
            z, status = m.forward(m._tensor(d['x'])[None], par)
            torch.testing.assert_close(m._gamma[0], m._tensor(d['g']), atol=1e-10, rtol=0)
            tau = rollout(m, par, m._tensor(d['x']), z.reshape(16, 16)[:-1, 4:6])
            paths[mode] = tau
            if mode == 'base':
                original_params = par
            summary = evaluate(m, par, tau, j)
            rows.append(
                dict(k=k,
                     mode=mode,
                     status=SQPStatus(int(status[0])).name,
                     **summary,
                     old_plan_cost=evaluate(m, par, paths['base'], j)['total'],
                     cost_on_base_ref=evaluate(m, original_params, tau, j)['total']))
            print(k, mode, rows[-1]['status'],
                  *[round(summary[t], 4) for t in ['acc', 'hmin', 'penalty', 'total']])
    save('isolate', rows)


if __name__ == '__main__':
    run()
