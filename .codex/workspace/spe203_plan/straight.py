"""Perfectly modelled, static obstacle. An unobstructed way around it is unavailable."""
from probe import model, solve, evaluate, save
import sys
import numpy as np
import torch
from geometry import separating_gap
from drive.env.reference import speed_target


@torch.no_grad()
def run(distance, mode, decel):
    m = model(199)
    m.reset()
    x = np.array([0., 0., 0., 10.])
    arc = np.arange(0., 42., .5)
    traffic = (np.tile([[distance, 0.], [1e4, 0.], [1e4, 0.]], (16, 1, 1)), np.zeros(
        (16, 3, 1)), np.array([5.74, 4., 4.]), np.array([2.30, 2., 2.]), np.array([1., 0., 0.]))
    rows = []
    for k in range(100):
        route = np.column_stack([arc, x[0] + arc, np.zeros_like(arc), np.zeros_like(arc)])
        target = 10.
        if mode == 'joint':
            target, _ = speed_target(route, traffic, .1, 10., 1.5, 2.)
        v = x[3]
        t = np.arange(16) * .1
        vr = np.minimum(target, v + 2.5 * t) if v <= target else np.maximum(target, v - decel * t)
        pos = x[0] + np.r_[0., np.cumsum(.1 * vr[:-1])]
        d = dict(x=x,
                 pref=np.column_stack([pos, np.zeros(16)]),
                 psi=np.zeros(16),
                 vr=vr,
                 left=np.full((16, 1), 1.75),
                 right=np.full((16, 1), 1.75),
                 p=traffic[0],
                 yaw=traffic[1][:, :, 0],
                 length=traffic[2],
                 width=traffic[3],
                 mask=traffic[4])
        par, plan, tau, info = solve(m, d)
        out = evaluate(m, par, tau, 0)
        x = tau[1, :4].cpu().numpy()
        gap = separating_gap(x, [distance, 0., 0.])
        rows.append(
            dict(k=k,
                 mode=mode,
                 distance=distance,
                 target=target,
                 decel=decel,
                 v_next=x[3],
                 gap=gap,
                 **info,
                 **out))
        if gap < 0 or x[3] < .05: break
    print(mode, distance, decel, k + 1, gap, x[3], min(r['gap'] for r in rows),
          sum(r['status'] != 'CONVERGED' for r in rows))
    save(f'straight_{mode}_{distance}_{decel}', rows)


if __name__ == '__main__':
    run(int(sys.argv[1]), sys.argv[2], float(sys.argv[3]))
