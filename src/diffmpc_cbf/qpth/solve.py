import torch
from enum import Enum
from torch import Tensor
from ..utils import *

factor_kkt_eye = None

class QPSolver:
    def __init__(self):
        ...

    @torch.no_grad()
    def forward(self, Q: Tensor, p: Tensor, G: Tensor, h: Tensor, A: Tensor, b: Tensor, eps: float, maxIter: int) -> Tensor:
        # update size
        self._bsz, self._gd, self._vd = G.shape
        self._xd = A.shape[1]
        self._device, self._dtype = Q.device, Q.dtype
        # self._Q, self._p, self._G, self._h, self._A, self._b = Q, p, G, h, A, b
        
        qlu, slu, R = self.pre_factor_kkt(Q, G, A)
        d = torch.ones_like(h)
        self.factor_kkt(slu, R, d)
        x, s, z, y = self.solve_kkt(qlu, d, G, A, slu, p, torch.zeros_like(h), -h, -b)
        s, z = self.interior(s), self.interior(z)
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
            done = (best < eps) | (stale >= 12) | ~torch.isfinite(error)
            if done.all():
                break
            d = z / s
            self.factor_kkt(slu, R, d)
            _, ds, dz, _ = self.solve_kkt(qlu, d, G, A, slu, rx, z, rz, ry)
            alpha = torch.minimum(self.boundary_step(s, ds), self.boundary_step(z, dz)).clamp_max(1)
            mu_aff = ((s + alpha * ds) * (z + alpha * dz)).mean(1, keepdim=True)
            sigma = (mu_aff / mu).pow(3)
            corrected = z + (ds * dz - sigma * mu) / s
            # When the predictor-corrector stalls, take a centered Newton step.
            corrected = torch.where(stale >= 2, z - 0.2 * mu / s, corrected)
            dx, ds, dz, dy = self.solve_kkt(qlu, d, G, A, slu, rx, corrected, rz, ry)
            alpha = (0.999 * torch.minimum(self.boundary_step(s, ds), self.boundary_step(z, dz))).clamp_max(1)
            x, s, z, y = (torch.where(done, v, v + alpha * dv)
                        for v, dv in zip((x, s, z, y), (dx, ds, dz, dy)))
        return solution

    def boundary_step(self, value: Tensor, direction: Tensor) -> Tensor:
        # Zero directions (including signed zeros on padded constraints) never bind.
        return torch.where(direction < 0, -value / direction, torch.inf).amin(1, keepdim=True)

    def interior(self, value: Tensor) -> Tensor:
        minimum = value.amin(1, keepdim=True)
        return value + (1 - minimum).clamp_min(0)

    def get_step(self, v, dv):
        a = -v / dv
        # Positive directions cannot hit the non-negativity boundary.  Replace
        # them with a value that cannot become the row-wise minimum without
        # relying on Python's max() over a device tensor.
        safe = torch.maximum(a.max(), a.new_tensor(1.0))
        a = torch.where(dv > 0, safe, a)
        return a.amin(dim=1)

    def unpack_kkt(self, v, nz, nineq, neq):
        i = 0
        x = v[:, i:i + nz]
        i += nz
        s = v[:, i:i + nineq]
        i += nineq
        z = v[:, i:i + nineq]
        i += nineq
        y = v[:, i:i + neq]
        return x, s, z, y

    @staticmethod
    def solve_kkt(Q_LU: Tensor, d: Tensor, G: Tensor, A: Tensor, S_LU: Tensor, rx: Tensor, rs: Tensor, rz: Tensor, ry: Tensor):
        """ Solve KKT equations for the affine step"""
        nineq, nz, neq, nBatch = get_sizes(G, A)

        invQ_rx: Tensor = torch.linalg.lu_solve(*Q_LU, rx.unsqueeze(2)).squeeze(2)
        if neq > 0:
            h = torch.cat((invQ_rx.unsqueeze(1).bmm(A.transpose(1, 2)).squeeze(1) - ry,
                        invQ_rx.unsqueeze(1).bmm(G.transpose(1, 2)).squeeze(1) + rs / d - rz), 1)
        else:
            h = invQ_rx.unsqueeze(1).bmm(G.transpose(1, 2)).squeeze(1) + rs / d - rz

        w = torch.linalg.lu_solve(*S_LU, -h.unsqueeze(2)).squeeze(2)

        g1 = -rx - w[:, neq:].unsqueeze(1).bmm(G).squeeze(1)
        if neq > 0:
            g1 -= w[:, :neq].unsqueeze(1).bmm(A).squeeze(1)
        g2 = -rs - w[:, neq:]

        dx = torch.linalg.lu_solve(*Q_LU, g1.unsqueeze(2)).squeeze(2)
        ds = g2 / d
        dz = w[:, neq:]
        dy = w[:, :neq] if neq > 0 else None
        return dx, ds, dz, dy

    @staticmethod
    def pre_factor_kkt(Q: Tensor, G: Tensor, A: Tensor):
        '''
        Perform all one-time factorizations and cache relevant matrix products

        Arguments:
            - Q[b, vd, vd]
            - G[b, gd, vd]
            - A[b, xd, vd]
        '''
        _gd, _vd, _xd, _bsz = get_sizes(G, A)

        Q_LU = QPSolver.lu_hack(Q)

        # S = [ A Q^{-1} A^T        A Q^{-1} G^T          ]
        #     [ G Q^{-1} A^T        G Q^{-1} G^T + D^{-1} ]
        #
        # We compute a partial LU decomposition of the S matrix
        # that can be completed once D^{-1} is known.
        # See the 'Block LU factorization' part of our website
        # for more details.

        G_invQ_GT: Tensor = G @ torch.linalg.lu_solve(*Q_LU, G.permute(0, 2, 1)) # GQG^T, (b, gd, gd)
        R = G_invQ_GT.clone()
        S_LU_pivots = torch.arange(1, 1+_xd+_gd, device=Q.device, dtype=torch.int32).unsqueeze(0).repeat(_bsz, 1) # (b, xd+gd)
        
        if _xd > 0:
            invQ_AT = torch.linalg.lu_solve(*Q_LU, A.permute(0, 2, 1)) # QA^T, (b, vd, xd)
            A_invQ_AT = A @ invQ_AT
            G_invQ_AT = G @ invQ_AT

            LU_A_invQ_AT = QPSolver.lu_hack(A_invQ_AT)
            P_A_invQ_AT, L_A_invQ_AT, U_A_invQ_AT = torch.lu_unpack(*LU_A_invQ_AT)
            P_A_invQ_AT = P_A_invQ_AT.type_as(A_invQ_AT)

            S_LU_11 = LU_A_invQ_AT[0]
            U_A_invQ_AT_inv = torch.linalg.lu_solve(
                *LU_A_invQ_AT, P_A_invQ_AT.bmm(L_A_invQ_AT))
            S_LU_21 = G_invQ_AT.bmm(U_A_invQ_AT_inv)
            T = torch.linalg.lu_solve(
                *LU_A_invQ_AT, G_invQ_AT.transpose(1, 2))
            S_LU_12 = U_A_invQ_AT.bmm(T)
            S_LU_22 = torch.zeros(_bsz, _gd, _gd).type_as(Q)
            S_LU_data = torch.cat((torch.cat((S_LU_11, S_LU_12), 2),
                                torch.cat((S_LU_21, S_LU_22), 2)),
                                1)
            S_LU_pivots[:, :_xd] = LU_A_invQ_AT[1]

            R -= G_invQ_AT.bmm(T)
        else:
            S_LU_data = torch.zeros(_bsz, _gd, _gd).type_as(Q)
        
        S_LU = [S_LU_data, S_LU_pivots]
        return Q_LU, S_LU, R

    @staticmethod
    def factor_kkt(S_LU, R, d):
        """ Factor the U22 block that we can only do after we know D. """
        global factor_kkt_eye
        nBatch, nineq = d.size()
        neq = S_LU[1].size(1) - nineq
        # TODO: There's probably a better way to add a batched diagonal.
        if (factor_kkt_eye is None or factor_kkt_eye.size() != (nBatch, nineq, nineq)
                or factor_kkt_eye.device != R.device):
            factor_kkt_eye = torch.eye(
                nineq, device=R.device, dtype=torch.bool
            ).unsqueeze(0).expand(nBatch, -1, -1)
        T = R.clone()
        T[factor_kkt_eye] += (1. / d).squeeze().view(-1)

        T_LU = QPSolver.lu_hack(T)

        if not T.is_cuda:
            # TODO: Don't use pivoting in most cases because
            # torch.lu_unpack is inefficient here:
            oldPivotsPacked = S_LU[1][:, -nineq:] - neq
            oldPivots, _, _ = torch.lu_unpack(
                T_LU[0], oldPivotsPacked, unpack_data=False)
            newPivotsPacked = T_LU[1]
            newPivots, _, _ = torch.lu_unpack(
                T_LU[0], newPivotsPacked, unpack_data=False)

            # Re-pivot the S_LU_21 block.
            if neq > 0:
                S_LU_21 = S_LU[0][:, -nineq:, :neq]
                S_LU[0][:, -nineq:,
                        :neq] = newPivots.transpose(1, 2).bmm(oldPivots.bmm(S_LU_21))

            # Add the new S_LU_22 block pivots.
            S_LU[1][:, -nineq:] = newPivotsPacked + neq

        # Add the new S_LU_22 block.
        S_LU[0][:, -nineq:, -nineq:] = T_LU[0]

    @staticmethod
    def lu_hack(x: Tensor) -> Tuple[Tensor, Tensor]:
        '''
        Arguments:
            - x[nr, nc] or [b, nr, nc]
        '''
        data, pivots = torch.linalg.lu_factor(x, pivot=not x.is_cuda)

        if x.is_cuda:
            if x.ndimension() == 2:
                pivots = torch.arange(1, 1+x.shape[0]).int().to(x.device) # (nr, )
            elif x.ndimension() == 3:
                pivots = torch.arange(1, 1+x.shape[1]).unsqueeze(0).repeat(x.shape[0], 1).int().to(x.device) # (b, nr)
        return data, pivots
