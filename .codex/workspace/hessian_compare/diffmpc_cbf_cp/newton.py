"""Experimental options for the second order MetaDrive problem (m=2)."""

import torch


@torch.no_grad()
def weighted_curvature(s, zeta, params, Q):
    # Differentiate the local weighted dynamics and barrier using the *previous*
    # NLP multiplier estimate. All time blocks are independent before HOCBF.
    b, T, nx, nu, nv, nt = s._bsz, s._T, s._nx, s._nu, s._nv, s._ntau
    # Here f(x,u) - x_next = 0 and -HOCBF - slack <= 0.
    mult = s._dvneq[:b]
    w = (
        (s._brwt.detach().mT @ mult[:, : s._Tm, : s._nb].transpose(1, 2).unsqueeze(-1))
        .squeeze(-1)
        .transpose(1, 2)
    )
    lower = mult[:, 0, s._nb : 2 * s._nb]
    w[:, 1] += lower
    w[:, 0] -= lower * (1 - s._gamma[:, 0, :, 0].detach())
    with torch.enable_grad():
        tau = zeta[:b, :, :nt].detach().requires_grad_()
        f = s._dynamic(tau[:, :T], s._tcon(params["dynamic"]))
        h = s._barrier(tau[:, :, :nx], s._tcon(params["barrier"], "full"))
        val = (f * s._dveq[:b, 1:]).sum() - (h * w).sum()
        g = torch.autograd.grad(val, tau, create_graph=True)[0]
        H = torch.autograd.grad(
            g.sum((0, 1)), tau, torch.eye(nt, device=Q.device, dtype=Q.dtype), is_grads_batched=True
        )[0].movedim(0, -2)
    return H


@torch.no_grad()
def reduced_curvature(s, zeta, params, Q):
    b, T, nx, nu, nv, nt = s._bsz, s._T, s._nx, s._nu, s._nv, s._ntau
    rows = torch.arange(T + 1, device=Q.device)[:, None] * nv
    ix = (rows + torch.arange(nx, device=Q.device)).flatten()
    iu = (rows[:-1] + nx + torch.arange(nu, device=Q.device)).flatten()
    it = (rows + torch.arange(nt, device=Q.device)).flatten()
    # Z maps a control step to a linearized feasible state/control step.
    A = s._Av[:b].detach()
    Z = Q.new_zeros(b, Q.size(-1), nu * T)
    Z[:, ix] = torch.linalg.solve_triangular(-A[:, :, ix], A[:, :, iu], upper=False, unitriangular=True)
    Z[:, iu] = torch.eye(nu * T, device=Q.device, dtype=Q.dtype)
    if s._correction == "active":
        s._Z = Z
    if getattr(s, "gn", False):
        # Keep exactly the same feasibility/active-set correction in both arms.
        return Q
    H = weighted_curvature(s, zeta, params, Q)
    Zt = Z[:, it].view(b, T + 1, nt, -1)
    correction = (Zt.mT @ H @ Zt).sum(1)
    base = Z.mT @ Q @ Z
    # Keep a small multiple of the positive stage costs, lift the remaining
    # curvature onto controls. Rebuild from a fresh Q each iteration.
    remain = 0.98 * base + correction
    # Fall back to the original stage Hessian per sample on invalid curvature.
    finite = torch.isfinite(remain).all(dim=(1, 2), keepdim=True)
    remain = torch.where(finite, remain, 0.0)
    d, V = torch.linalg.eigh((remain + remain.mT) * 0.5)
    B = (V * d.clamp_min(0).unsqueeze(1)) @ V.mT
    out = Q.clone()
    out[:, it[:, None], it] *= 0.02
    out[:, iu[:, None], iu] += B
    return torch.where(finite, out, Q)


def corrected_search(s, step, eq, ineq, pred, x0, params, active):
    """Line search with second-order dynamics correction and slack restoration."""
    b = s._bsz
    alpha = s._ls_alpha_init * s._ones(b)
    accepted = torch.zeros_like(active)
    s._accepted_z = s._zeta[:b].clone()
    if not active.any():
        return accepted, alpha
    curr = s._metricfunc(s._zeta, eq, ineq, x0, params)
    L = -s._A[:b, :, :, :, : s._nx].reshape(b, (s._T + 1) * s._nx, -1)
    for _ in range(s._ls_max_num):
        pending = active & ~accepted
        if not pending.any():
            break
        z = s._zeta[:b] + alpha[:, None, None] * step
        f = s._dynamic(z[:, : s._T, : s._ntau], s._tcon(params["dynamic"]))
        defect = torch.cat([x0[:, None], f], 1) - z[:, :, : s._nx]
        dz = torch.linalg.solve_triangular(L, defect.reshape(b, -1, 1), upper=False, unitriangular=True)
        z[:, :, : s._nx] += dz.view_as(defect)
        if s._correction == "active":
            active_correct(s, z, step, alpha, ineq, params, L)
        # For fixed states and controls, the minimum nonnegative soft slack
        # is the positive part of the HOCBF violation.
        h = s._barrier(z[:, :, : s._nx], s._tcon(params["barrier"], "full"))
        hoc = (s._brwt @ h.transpose(1, 2).unsqueeze(-1)).squeeze(-1).transpose(1, 2)
        z[:, : s._Tm, s._ntau : s._ntau + s._nb] = (-hoc).relu()
        z[:, 0, s._ntau + s._nb :] = ((1 - s._gamma[:, 0, :, 0]) * h[:, 0] - h[:, 1]).relu()
        score = s._metricfunc(z, eq, ineq, x0, params, mode="temp")
        ok = pending & (score <= curr + 1e-4 * alpha * pred + 1e-8)
        s._accepted_z[ok] = z[ok]
        accepted |= ok
        alpha = torch.where(pending & ~ok, alpha * s._ls_decay_rate, alpha)
    return accepted, alpha


def active_correct(s, z, step, alpha, ineq, params, L):
    """Remove second-order residual in the binding HOCBF rows along the
    linearized dynamics null space, excluding controls at their bounds."""
    b = s._bsz
    t = s._T
    n = s._nb

    def rows(v):
        v = v.reshape(b, t, -1)
        return torch.cat([v[:, : s._Tm, :n].flatten(1), v[:, 0, n : 2 * n]], 1)

    lam = rows(ineq)
    use = (lam > 1e-3) & (lam < s._slack_weight[0] - 1e-3)
    if not use.any():
        return
    # The residual after restoration should equal that of the original linear model.
    h = s._barrier(z[:, :, : s._nx], s._tcon(params["barrier"], "full"))
    hoc = (s._brwt @ h.transpose(1, 2).unsqueeze(-1)).squeeze(-1).transpose(1, 2)
    low = h[:, 1] - (1 - s._gamma[:, 0, :, 0]) * h[:, 0]
    margin = torch.cat([hoc.flatten(1), low], 1)
    target = rows(s._qv[:b] - alpha[:, None] * (s._Gv[:b] @ step.flatten(1).unsqueeze(-1)).squeeze(-1))
    slack = torch.cat([z[:, : s._Tm, s._ntau : s._ntau + n].flatten(1), z[:, 0, s._ntau + n :]], 1)
    err = (margin + slack - target) * use
    GZ = (s._Gv[:b] @ s._Z).view(b, t, s._ng, -1)
    J = torch.cat([GZ[:, : s._Tm, :n].flatten(1, 2), GZ[:, 0, n : 2 * n]], 1)
    u = z[:, :t, s._nx : s._ntau]
    free = ((u > s._umin + 1.0e-5) & (u < s._umax - 1.0e-5)).flatten(1)
    J = J * use[:, :, None] * free[:, None, :]
    mat = J.mT @ J
    mat.diagonal(dim1=-2, dim2=-1).add_(1.0e-7)
    du = torch.linalg.solve(mat, J.mT @ err.unsqueeze(-1)).view_as(u)
    du = (u + du).clamp(s._umin, s._umax) - u
    change = (s._Z @ du.flatten(1).unsqueeze(-1)).view_as(z)
    good = change.flatten(1).norm(dim=1) < 0.5 * alpha * step.flatten(1).norm(dim=1)
    z[good] += change[good]
    f = s._dynamic(z[:, :t, : s._ntau], s._tcon(params["dynamic"]))
    d = f - z[:, 1:, : s._nx]
    d = torch.cat([torch.zeros_like(d[:, :1]), d], 1)
    # A different batch member may be the only one with an active constraint.
    adjust = torch.linalg.solve_triangular(
        L, d.flatten(1).unsqueeze(-1), upper=False, unitriangular=True
    ).view_as(d)
    z[:, :, : s._nx] += torch.where(use.any(dim=1)[:, None, None], adjust, 0.0)
