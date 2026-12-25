"""Counterfactual solves at fixed inputs and a separate exactly modeled closed loop."""
from geometry import separating_gap
import csv
import json
from pathlib import Path
import numpy as np
import torch
from diffmpc_cbf_cp import SQPStatus, SystemParams
from replay import model


def params(m, d):
    batch = lambda a: m._tensor(a).unsqueeze(0)
    refs = dict(pref=batch(d['pref']), psiref=batch(d['psi']).unsqueeze(-1))
    cost = dict(**refs, vref=batch(d['vr']).unsqueeze(-1))
    barrier = dict(**refs,
                   pvc=batch(d['p']),
                   psivc=batch(d['yaw']).unsqueeze(-1),
                   lenvc=batch(d['length']),
                   widvc=batch(d['width']),
                   maskvc=batch(d['mask']),
                   nleft=batch(d['left']),
                   nright=batch(d['right']))
    return SystemParams({
        'cost': {
            k: (v, 0)
            for k, v in cost.items()
        },
        'barrier': {
            k: (v, 0)
            for k, v in barrier.items()
        } | {
            'gamma': (.2, None)
        }
    })


def rollout(m, par, x, u):
    xs = [x]
    residual = par['dynamic'][0]['hid'][0]
    assert residual.abs().max() == 0
    for k, uk in enumerate(u):
        tau = torch.cat([xs[-1], uk])[None]
        xs.append(m._dynamic._define_dynamic_equation(tau, {'hid': residual[k:k + 1]})[0])
    actions = torch.cat([u, u.new_zeros(1, 2)])
    return torch.cat([torch.stack(xs), actions], -1)


def evaluate(m, par, tau, slot):
    """Use the real cost and barrier with the same frozen weights as the solve."""
    h = m._barrier.forward(tau[None, :, :4], m.tcon(par['barrier'], 'full'))[0]
    g = m._gamma[0]
    first = h[1:] - (1 - g[:, :, 0]) * h[:-1]
    second = first[1:] - (1 - g[:-1, :, 1]) * first[:-1]
    torch.testing.assert_close(second.T, (m._brwt[0] @ h.T.unsqueeze(-1)).squeeze(-1))
    slack = torch.relu(-torch.cat([first[:1], second]))
    rho, quad = m._slack_weight
    penalty = (rho * slack + .5 * quad * slack.square()).sum()
    track = m._cost.get_cost(tau[None], m.tcon(par['cost'], 'full')).sum()
    return {
        key: float(value)
        for key, value in dict(acc=tau[0, 4],
                               steer=tau[0, 5],
                               min_acc=tau[:-1, 4].min(),
                               final_v=tau[-1, 3],
                               h0=h[0, slot],
                               h1=h[1, slot],
                               hmin=h[1:, slot].min(),
                               other_min=h[1:, [j for j in range(3) if j != slot]].min(),
                               road_min=h[1:, 3:].min(),
                               psi1=first[0, slot],
                               psi2min=second[:, slot].min(),
                               slack_sum=slack.sum(),
                               slack_truck=slack[:, slot].sum(),
                               tracking=track,
                               penalty=penalty,
                               total=track + penalty).items()
    }


def solve(m, d):
    par = params(m, d)
    if 'warm' in d:
        m.reset()
        m._zeta[0].copy_(m._tensor(d['warm']))
    z, status = m.forward(m._tensor(d['x'])[None], par)
    plan = z.reshape(16, 16)
    tau = rollout(m, par, m._tensor(d['x']), plan[:-1, 4:6])
    err = float((tau[:, :4] - plan[:, :4]).abs().max())
    return par, plan, tau, dict(status=SQPStatus(int(status[0])).name, dyn_error=err)


def save(name, rows):
    with open(name + '.csv', 'w') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def straight(m):
    m.reset()
    x = np.array([0., 0., 0., 10.])
    rows = []
    for k in range(35):
        vref = np.minimum(10., x[3] + .25 * np.arange(16))
        pos = x[0] + np.r_[0., np.cumsum(.1 * vref[:-1])]
        d = dict(x=x,
                 pref=np.stack([pos, np.zeros(16)], 1),
                 psi=np.zeros(16),
                 vr=vref,
                 left=np.full((16, 1), 1.75),
                 right=np.full((16, 1), 1.75),
                 p=np.tile([[22., 0.], [1e4, 0.], [1e4, 0.]], (16, 1, 1)),
                 yaw=np.zeros((16, 3)),
                 length=[5.74, 4., 4.],
                 width=[2.30, 2., 2.],
                 mask=[1., 0., 0.])
        par, plan, tau, info = solve(m, d)
        out = evaluate(m, par, tau, 0)
        rows.append(dict(k=k, mode='MPC', x=x[0], v=x[3], **info, **out))
        print(k, info['status'],
              *(round(out[key], 4) for key in ['acc', 'h0', 'h1', 'hmin', 'slack_sum', 'total']))
        if k == 0:
            for a in [-3., -4., -5.]:
                alt = rollout(m, par, m._tensor(x), m._tensor([[a, 0.]] * 15))
                rows.append(
                    dict(k=k,
                         mode=f'brake{a}',
                         x=x[0],
                         v=x[3],
                         status='candidate',
                         dyn_error=0.,
                         **evaluate(m, par, alt, 0)))
        # Perfect execution of first control, no simulator or action conversion.
        x = tau[1, :4].cpu().numpy()
        if separating_gap(x, [22., 0., 0.]) < 0:
            print('body overlap at', k + 1, x)
            break
    save('straight', rows)


if __name__ == '__main__':
    with torch.no_grad():
        straight(model(199))
