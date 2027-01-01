"""Single-frame, active-set NLP sensitivities. CPU float64, m=2, T=15."""
import json
import torch
from compare import setup, SystemParams

# Actual variables, omitting dummy terminal control and padded slack variables.
ix = torch.tensor([
    t * 19 + i for t in range(16) for i in range(19)
    if i < 7 or (t < 15 and i < 9) or (t < 14 and i < 14) or t == 0
])
n = len(ix)
ny = 112


def kkt(H, C):
    return torch.cat((torch.cat((H, C.T), 1), torch.cat((C, C.new_zeros(len(C), len(C))), 1)))


def directions(s):
    params = (s._cost._ctx_net._net[-1].bias, s._barrier.vhgm_net._net[-1].bias,
              s._barrier.rdgm_net._net[-1].bias)
    # en, v and steering cost, then first gamma logit in both barrier nets.
    return params, params[0].new_tensor([[0, 1, 0, .5, 0, -.5, 0, 0, 0, 0],
                                         [0, 0, 0, 0, 0, 0, 1, 0, 1, 0]])


def vjp(out, s, seeds):
    params, D = directions(s)
    return torch.stack(
        [D @ torch.cat(torch.autograd.grad(out, params, r, retain_graph=True)) for r in seeds]).detach()


def evaluate(s, x, pm, w, active, second=True):
    z = w.new_zeros(304)
    z[ix] = w[:n]
    z = z.reshape(1, 16, 19)
    y, mu = w[n:n + ny], w[n + ny:]
    if second:
        s._dveqv[0].copy_(y)
        s._dvneqv.zero_()
        s._dvneqv[0, active] = mu
    zero, one, two = s._prepare_terms(z, pm, (0, 1, 2) if second else (0, 1))
    s._update_zero_order_term(z, x, zero['dynamic'], zero['barrier'])
    s._update_one_order_term(z, one['cost'], one['dynamic'], one['barrier'])
    s._get2Dview()
    C = torch.cat([s._Av[0], s._Gv[0, active]])[:, ix]
    F = torch.cat([s._pv[0, ix] + C.T @ w[n:], -s._bv[0], -s._qv[0, active]])
    if not second:
        return F
    s.polished_reduced = s._update_two_order_term(
        z, two['cost'], two['dynamic'], two['barrier'], s._dveq, s._dvneq)
    Q = s._Qv
    H = Q[0].clone()
    t = torch.arange(16)
    H.view(16, 19, 16, 19)[t, :9, t, :9] += two['dynamic'][0]
    return F, C, H[ix][:, ix], z


def polish(s, x, pm, w, active):
    for iteration in range(20):
        F, C, H, z = evaluate(s, x, pm, w, active)
        if float(F.abs().max()) < 1e-10 or iteration == 19:
            break
        w = w - torch.linalg.solve(kkt(H, C), F)
    err = float(F.abs().max())
    margin = float(s._qv[0, ~active].min())
    dual = float(w[n + ny:].min())
    sigma = float(torch.linalg.svdvals(C).min())
    N = torch.linalg.qr(C.T, mode="complete").Q[:, len(C):]
    mineig = float(torch.linalg.eigvalsh(N.T @ H @ N).min()) if N.shape[1] else 1.
    if not (err < 1e-8 and min(margin, dual, sigma, mineig) > 1e-9 and len(C) <= n):
        raise ValueError(f"invalid local solution {err=} {margin=} {dual=} {sigma=} {mineig=}")
    return w, C, H, z, err


@torch.no_grad()
def check(seed, frame, warm):
    s, x, p = setup(seed, frame, warm, 'reduced')
    s._bsz = 1
    s._zeta.copy_(s._zeta_cache)
    s._reconstruct(x, SystemParams(p))
    tau = s._zeta[:, :, :9].clone()
    with torch.enable_grad():
        out, st = s(x, SystemParams(p))
        if st.item() != 1:
            raise ValueError('forward failed')
        implicit = vjp(out[0, 7:9], s, torch.eye(2, dtype=out.dtype))
    s._bsz = 1
    pm = s._perception(tau, SystemParams(p))
    _, y, m = s._solution
    active = (m[0] > 1e-5) & (s._qv[0] < 1e-5)
    w0 = torch.cat([out[0, ix], y[0], m[0, active]])
    try:
        w, C, H, z, err = polish(s, x, pm, w0, active)
        mask_source = "primal"
    except ValueError:
        # Add omitted constraints violated by the polished nominal point.
        # Do not change the active set in any perturbed solve.
        omitted = (s._qv[0] < -1e-9) & ~active
        if not omitted.any():
            raise
        active |= omitted
        w0 = torch.cat([out[0, ix], y[0], m[0, active]])
        w, C, H, z, err = polish(s, x, pm, w0, active)
        mask_source = "added_violations"
    Q = s._Qv
    red = s.polished_reduced[0, ix][:, ix]
    hs = {
        'exact': H,
        'gn': Q[0, ix][:, ix],
        'reduced': red,
        'reg': red + s._qp_regs[0] * torch.eye(n, dtype=H.dtype)
    }
    Z = s._Z[0, ix]
    gap = float((Z.T @ (red - H) @ Z).abs().max())
    assert (C[:ny] @ Z).abs().max() < 1e-9
    assert (H - H.T).abs().max() < 1e-8
    ctrl = torch.eye(len(w), dtype=w.dtype)[7:9]
    jac = {'implicit': implicit.tolist()}
    # Differentiate the KKT residual, including the parameter dependence of gamma.
    with torch.enable_grad():
        pm = s._perception(tau, SystemParams(p))
        F = evaluate(s, x, pm, w, active, False)
        for name, h in hs.items():
            adj = -torch.linalg.solve(kkt(h, C).T, ctrl.T).T
            jac[name] = vjp(F, s, adj).tolist()
    # Release any graph-bearing buffers before the finite difference solves.
    for name in ('_p', '_A', '_G', '_q', '_b'):
        setattr(s, name, getattr(s, name).detach().clone())
    s._get2Dview()
    params, D = directions(s)
    orig = torch.cat(params)

    def set_bias(val):
        for b, a in zip(params, val.split([len(b) for b in params])):
            b.copy_(a)

    errors = [err]
    for key, eps in [('fd', 1e-4), ('fd_half', 5e-5)]:
        cols = []
        for direction in D:
            u = []
            for sign in (1, -1):
                set_bias(orig + sign * eps * direction)
                pm = s._perception(tau, SystemParams(p))
                wp, _, _, _, e = polish(s, x, pm, w, active)
                errors.append(e)
                u.append(wp[7:9])
            cols.append((u[0] - u[1]) / (2 * eps))
        jac[key] = torch.stack(cols, 1).tolist()
    set_bias(orig)
    return dict(mask_source=mask_source,
                jac=jac,
                gap=gap,
                reg=s._qp_regs.item(),
                min_full=torch.linalg.eigvalsh(H).min().item(),
                active_cbfs=int(active.reshape(15, -1)[:, :10].sum()),
                kkt=max(errors),
                polish_du=(w[7:9] - w0[7:9]).abs().max().item())


def samples():
    for seed in range(203, 213):
        frames = torch.load(f"../dy_convergence/data/idm_{seed}.pt", weights_only=True)
        for k in [10, 30, frames[round(2 * (len(frames) - 1) / 3)][0]]:
            yield seed, k, False
        if seed < 208:
            for k in (25, 65, 105):
                yield seed, k, True


if __name__ == '__main__':
    with open('results/sensitivity.jsonl', 'w') as f:
        for seed, frame, warm in samples():
            row = dict(seed=seed, frame=frame, warm=warm)
            try:
                row.update(check(seed, frame, warm))
            except (ValueError, torch.linalg.LinAlgError) as e:
                row['skip'] = str(e)
            print(json.dumps(row), file=f, flush=True)
