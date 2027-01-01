"""Experimental options for the second order MetaDrive problem (m=2)."""

import torch


@torch.no_grad()
def weighted_curvature(s, zeta, params, Q):
    # Differentiate the local weighted dynamics and barrier using the *previous*
    # NLP multiplier estimate. All time blocks are independent before HOCBF.
    b, T, nx, nt = s._bsz, s._T, s._nx, s._ntau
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


def gauss_newton(s, pm):
    """J.T W J for MetaDrive's local affine tracking errors, fixed references and weights."""
    weights = s._cost.w * pm.getps('cost')['hid']
    psi = pm.getps('cost')['psiref'][..., 0]
    J = psi.new_zeros((*psi.shape, 6, 9))
    J[..., 0, 0] = J[..., 1, 1] = psi.cos()
    J[..., 1, 0] = -psi.sin()
    J[..., 0, 1] = psi.sin()
    J[..., [2, 3, 4, 5], [2, 3, 7, 8]] = 1
    return J.mT @ (weights.unsqueeze(-1) * J)
