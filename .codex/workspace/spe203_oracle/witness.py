"""Search for a zero-slack plan. Verify it with the original model and frozen gamma."""
import json
import numpy as np
import torch
from compare import load, gap
from probe import solve, rollout, evaluate
import original


def search(k=104):
    m = original.model(199)
    d = load('original')[k]
    j = int(np.argmax(d['length']))
    slow = load('../spe203_review/slow')
    uid, = [i for i, v in slow[k]['before'].items() if v == d['before'][d['ids'][j]]]
    future = np.array([s['before'][uid][:3] for s in slow[k:k + 16]])
    p, yaw = np.array(d['p']), np.array(d['yaw'])
    p[:, j], yaw[:, j] = future[:, :2], future[:, 2]
    d = dict(d, p=p, yaw=yaw)
    with torch.no_grad():
        par, plan, tau, info = solve(m, d)
    g = m._gamma[0]

    def check(t):
        out = evaluate(m, par, t, j)
        return dict(**out, min_gap=gap(t, d, j), controls=t[:-1, 4:6].tolist())

    report = {'mpc': check(tau)}
    # CPU batched single shooting. Residual network is identically zero.
    n = 48
    torch.manual_seed(42)
    dt = torch.float64
    a = torch.linspace(-4.95, -.1, n, dtype=dt)[:, None].repeat(1, 15)
    steer = tau[:-1, 5].cpu() + torch.randn(n, 15, dtype=dt) * .06
    u = torch.stack([a, 10 * steer], -1).requires_grad_()
    opt = torch.optim.Adam([u], lr=.065)
    br = {key: v[0].cpu() for key, v in par['barrier'][0].items() if key != 'gamma'}
    br['t'] = torch.arange(16)
    cost = {key: v[0].cpu() for key, v in par['cost'][0].items()}
    w = m._cost.w.cpu() * cost['hid']
    g = g.cpu()
    init = m._tensor(d['x']).cpu()
    dyn = m._dynamic

    def integrate(y):
        return torch.cat([y.new_zeros(n, 1), .1 * torch.cumsum(y, 1)], 1)

    best = float('inf')
    for iteration in range(800):
        a = u[:, :, 0]
        delta = u[:, :, 1] / 10
        beta = torch.atan(dyn._k * torch.tan(delta))
        v = init[3] + integrate(a)
        psi = init[2] + integrate(dyn._yaw_gain * v[:, :-1] * beta.sin() / dyn._lr)
        heading = psi[:, :-1] + beta
        x = init[0] + integrate(v[:, :-1] * heading.cos())
        y = init[1] + integrate(v[:, :-1] * heading.sin())
        states = torch.stack([x, y, psi, v], -1)
        h = torch.vmap(lambda z: m._barrier._define_barrier_function(z, br))(states)
        first = h[:, 1:] - (1 - g[:, :, 0]) * h[:, :-1]
        second = first[:, 1:] - (1 - g[:-1, :, 1]) * first[:, :-1]
        con = torch.cat([first[:, :1], second], 1)
        ref = cost['psiref'][:, 0]
        dx = x - cost['pref'][:, 0]
        dy = y - cost['pref'][:, 1]
        errors = torch.stack([
            dx * ref.cos() + dy * ref.sin(), dy * ref.cos() - dx * ref.sin(), psi - ref,
            v - cost['vref'][:, 0]
        ], -1)
        J = .5 * ((errors.square() * w[:, :4]).sum(
            (1, 2)) + (a.square() * w[:-1, 4] + delta.square() * w[:-1, 5]).sum(1))
        merit = (.001 - con).relu().square().sum((1, 2)) + J * 1e-7
        opt.zero_grad()
        merit.sum().backward()
        with torch.no_grad():
            feasible = J.masked_fill(con.amin((1, 2)) < 0, float('inf'))
            value, i = feasible.min(0)
            if value < best:
                best = float(value)
                controls = torch.stack([a[i], delta[i]], 1).clone()
            opt.step()
            u[:, :, 0].clamp_(-5., 2.8)
            u[:, :, 1].clamp_(-np.deg2rad(40) * 10, np.deg2rad(40) * 10)
            if iteration in (199, 399, 599):
                opt.param_groups[0]['lr'] *= .4
            if iteration % 100 == 99:
                print(iteration, con.amin((1, 2)).max().item(), best)
    if not np.isfinite(best):
        raise RuntimeError('No feasible witness found')
    candidate = rollout(m, par, m._tensor(d['x']), m._tensor(controls))
    alt = check(candidate)
    assert alt['slack_sum'] == 0. and alt['min_gap'] > 0.
    assert abs(best - alt['total']) < 1e-6
    report['witness'] = alt
    with open(f'witness{k}.json', 'w') as out:
        json.dump(report, out, indent=2)
    print({k: v for k, v in alt.items() if k != 'controls'})


if __name__ == '__main__':
    search()
