"""Batched Mehrotra iteration for the MPC QPs, using qpth's KKT factors."""
import torch
from torch import Tensor
from torch.autograd.function import BackwardCFunction
from typing import cast
from qpth.solvers.pdipm.batch import pre_factor_kkt, factor_kkt, solve_kkt
from ..utils import bmv


def boundary_step(value, direction):
    # Zero directions (including signed zeros on padded constraints) never bind.
    return torch.where(direction < 0, -value / direction, torch.inf).amin(1, keepdim=True)


def interior(value):
    minimum = value.amin(1, keepdim=True)
    return value + (1 - minimum).clamp_min(0)


@torch.no_grad()
def solve_qp(Q: Tensor, p: Tensor, G: Tensor, h: Tensor, A: Tensor, b: Tensor, eps: float, maxIter: int):
    qlu, slu, R = pre_factor_kkt(Q, G, A)
    d = torch.ones_like(h)
    factor_kkt(slu, R, d)
    x, s, z, y = solve_kkt(qlu, d, G, A, slu, p, torch.zeros_like(h), -h, -b)
    s, z = interior(s), interior(z)
    best = torch.full_like(h[:, :1], torch.inf)
    solution = x, y, z
    stale = torch.zeros_like(best)
    for _ in range(maxIter):
        rx = bmv(Q, x) + p + bmv(G.mT, z) + bmv(A.mT, y)
        rz = bmv(G, x) + s - h
        ry = bmv(A, x) - b
        mu = (s * z).mean(1, keepdim=True)
        error = sum(r.norm(dim=1, keepdim=True) for r in (rx, rz, ry)) + h.size(1) * mu
        improved = error < best
        solution = tuple(torch.where(improved, new, old)
                         for new, old in zip((x, y, z), solution))
        best = torch.where(improved, error, best)
        stale = torch.where(improved, 0, stale + 1)
        done = (best < eps) | (stale >= globals().get("patience", 12)) | ~torch.isfinite(error)
        if "history" in globals(): history.append((float(error[0]),int(stale[0])))
        if done.all():
            break
        d = z / s
        factor_kkt(slu, R, d)
        _, ds, dz, _ = solve_kkt(qlu, d, G, A, slu, rx, z, rz, ry)
        alpha = torch.minimum(boundary_step(s, ds), boundary_step(z, dz)).clamp_max(1)
        mu_aff = ((s + alpha * ds) * (z + alpha * dz)).mean(1, keepdim=True)
        sigma = (mu_aff / mu).pow(3)
        corrected = z + (ds * dz - sigma * mu) / s
        # When the predictor-corrector stalls, take a centered Newton step.
        corrected = torch.where(stale >= 2, z - 0.2 * mu / s, corrected)
        dx, ds, dz, dy = solve_kkt(qlu, d, G, A, slu, rx, corrected, rz, ry)
        alpha = (0.999 * torch.minimum(boundary_step(s, ds), boundary_step(z, dz))).clamp_max(1)
        x, s, z, y = (torch.where(done, v, v + alpha * dv)
                      for v, dv in zip((x, s, z, y), (dx, ds, dz, dy)))
    return solution


class ImplicitStep(torch.autograd.Function):
    """Differentiate a previously solved QP using qpth's regularized adjoint."""
    @staticmethod
    def forward(ctx: BackwardCFunction, Q: Tensor, p: Tensor, G: Tensor, h: Tensor, A: Tensor, b: Tensor, x: Tensor, y: Tensor, z: Tensor):
        ctx.save_for_backward(Q, G, h, A, x, y, z)
        return x

    @staticmethod
    def backward(ctx: BackwardCFunction, grad: Tensor):
        Q, G, h, A, x, y, z = ctx.saved_tensors
        Q, G, h, A, x, y, z = [cast(Tensor, x) for x in [Q, G, h, A, x, y, z]]

        qlu, slu, R = pre_factor_kkt(Q, G, A)
        d = z.clamp_min(1e-8) / (h - bmv(G, x)).clamp_min(1e-8)
        factor_kkt(slu, R, d)
        zeros = torch.zeros_like(z)
        dx, _, dz, dy = solve_kkt(qlu, d, G, A, slu, grad, zeros, zeros, torch.zeros_like(y))

        def outer(a: Tensor, b: Tensor) -> Tensor:
            return a.unsqueeze(-1) * b.unsqueeze(-2)

        dq = outer(dx, x)
        return ((dq + dq.mT) * 0.5, dx, outer(dz, x) + outer(z, dx), -dz,
                outer(dy, x) + outer(y, dx), -dy, None, None, None)
