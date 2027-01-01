import torch
from torch import Tensor
from torch.autograd.function import BackwardCFunction
from typing import cast
from qpth.solvers.pdipm.batch import pre_factor_kkt, factor_kkt, solve_kkt
from ..utils import *

class ImplicitStep(torch.autograd.Function):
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

        dq = outer(dx, x)
        return (dq + dq.mT) * 0.5, dx, outer(dz, x) + outer(z, dx), -dz, outer(dy, x) + outer(y, dx), -dy, None, None, None
