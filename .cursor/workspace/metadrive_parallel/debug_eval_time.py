'''Time one eval step the same way Trainer._eval does, and split the cost.'''
import time
from collections import defaultdict
from math import pi

import torch

from diffmpc_cbf_cp import ParallelDiffMPCBF, SystemParams
from diffmpc_cbf_cp.base.derivatives import DerivativesFunctionWrapper
import diffmpc_cbf_cp.diffmpc_cbf_parallel as solver

from .env import ParallelEnv, get_config
from .system import MetaDriveCost, MetaDriveDynamic, MetaDriveBarrier

ACC = defaultdict(float)
CNT = defaultdict(int)


def add(key, dt):
    ACC[key] += dt
    CNT[key] += 1
    if dt >= 0.25:
        print(f'  {key:28s} {dt:8.3f}s', flush=True)


def wrap(fn, key):
    def wrapped(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            add(key, time.perf_counter() - t0)
    return wrapped


def install_hooks():
    orig_call = DerivativesFunctionWrapper.__call__

    def timed_call(self, ipts, params, order=1):
        name = getattr(self._func, '__qualname__', 'fn').split('.')[-1]
        t0 = time.perf_counter()
        try:
            return orig_call(self, ipts, params, order)
        finally:
            add(f'deriv {name} o{order}', time.perf_counter() - t0)

    DerivativesFunctionWrapper.__call__ = timed_call
    solver.solve_qp = wrap(solver.solve_qp, 'solve_qp')


def report(title):
    print(f'\n== {title} ==', flush=True)
    for key, total in sorted(ACC.items(), key=lambda kv: -kv[1]):
        n = CNT[key]
        print(f'{key:32s} n={n:4d} total={total:8.3f}s mean={total/n:8.3f}s', flush=True)


def main():
    install_hooks()
    device = torch.device('cuda', index=0)
    dtype = torch.float64
    nx, nu, nb, T, m = 4, 2, 5, 15, 2
    nobs = nb - 2
    L, W = 4.51, 1.852
    vref, eps, gamma = 10.0, 1e-3, 0.2
    delta_t = 5 * 0.02
    seed = 201
    steps = 40

    print('building eval env', flush=True)
    t0 = time.perf_counter()
    env = ParallelEnv(
        num=1,
        config=get_config(10, seed, False),
        nu=nu, T=T, delta_t=delta_t, vref=vref, nobs=nobs,
    )
    print(f'env construct {time.perf_counter()-t0:.3f}s', flush=True)

    cost = MetaDriveCost(nx, nu, nb, T, vref, device, dtype)
    dynamic = MetaDriveDynamic(nx, nu, T, L, delta_t, eps, device, dtype)
    barrier = MetaDriveBarrier(nx, nu, nb, T, m, L, W, eps, device, dtype)
    umin = torch.tensor([-5.0, -pi/4], device=device, dtype=dtype)
    umax = torch.tensor([5.0, pi/4], device=device, dtype=dtype)
    mpc = ParallelDiffMPCBF(
        nx=nx, nu=nu, nb=nb, T=T, m=m, batch_size=1,
        cost=cost, dynamic=dynamic, barrier=barrier,
        umin=umin, umax=umax, device=device, dtype=dtype,
    )
    mpc.eval()

    def np2ts(*arrs):
        return [mpc._tensor(a) for a in arrs]

    try:
        print('reset', flush=True)
        t0 = time.perf_counter()
        mpc.reset()
        env.reset_async([seed])
        env.recv_step()
        print(f'reset roundtrip {time.perf_counter()-t0:.3f}s', flush=True)

        for k in range(steps):
            print(f'\n----- step {k} -----', flush=True)
            t0 = time.perf_counter()
            env.get_transitor_data_async()
            prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = env.recv_transitor()
            print(f'transitor {time.perf_counter()-t0:.3f}s', flush=True)
            prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = np2ts(
                prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks)

            params = SystemParams({
                'cost': {'pref': (prefs, 0), 'psiref': (psirefs, 0), 'vref': (vref, None)},
                'barrier': {
                    'pvc': (poses, 0), 'psivc': (headings, 0), 'lenvc': (lengths, 0), 'widvc': (widths, 0),
                    'maskvc': (masks, 0), 'gamma': (gamma, None),
                    'pref': (prefs, 0), 'psiref': (psirefs, 0), 'nleft': (nlefts, 0), 'nright': (nrights, 0),
                },
            })

            t0 = time.perf_counter()
            env.get_ego_state_async()
            x_curr = mpc._tensor(env.recv_egostate())
            print(f'ego {time.perf_counter()-t0:.3f}s x={tuple(x_curr.shape)}', flush=True)

            qp_before = CNT['solve_qp']
            t0 = time.perf_counter()
            with torch.no_grad():
                zeta, status = mpc.forward(x_curr, params)
            torch.cuda.synchronize()
            print(
                f'forward {time.perf_counter()-t0:.3f}s qp={CNT["solve_qp"]-qp_before} status={status.tolist()}',
                flush=True,
            )

            t0 = time.perf_counter()
            u = zeta[:, nx:nx+nu].detach().clone()
            env.ctrl2act_async(u)
            actions = env.recv_ctrl2act()
            print(f'ctrl2act {time.perf_counter()-t0:.3f}s', flush=True)

            t0 = time.perf_counter()
            env.step_async(actions)
            env.recv_step()
            print(f'step {time.perf_counter()-t0:.3f}s', flush=True)
    finally:
        env.close()
        report('final')


if __name__ == '__main__':
    main()
