from . import Cost, Dynamic, Barrier
from .base import Tau, SQPStatus
from .utils import *
import torch
import torch.nn.functional as F
from torch import Tensor
import torch.nn as nn
from typing import List, Dict, Tuple, Optional, Union, Any, cast
from qpth.qp import QPFunction


class ParallelDiffMPCBF(nn.Module):
    def __init__(
        self,
        nx: int,
        nu: int,
        nb: int,
        T: int,
        batch_size: int,
        cost: Cost,
        dynamic: Dynamic,
        barrier: Barrier,
        umin: Tensor, # (nu, )
        umax: Tensor,
        metric_weight: List[float] = [10.0, 5.0],
        slack_weight: List[float] = [10, 10],
        min_iter_nums: int = 2,
        max_iter_nums: int = 80,
        max_reg_nums: int = 5,
        qp_reg_init: float = 0.1,
        qp_reg_max: float = 1e3,
        reg_factor: float = 10.0,
        # qp_config: List[Tuple] = [(1e-5, 20), (1e-7, 30), (1e-8, 50)],
        qp_config: List[Tuple] = [(1e-5, 200)],
        ls_alpha_init: float =1.0,
        ls_max_num: int = 10,
        ls_decay_rate: float = 0.5,
        two_order_mode: str = 'nodv', # 'full', 'nodv'
        device: torch.device = torch.device('cpu'),
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self._nx = nx
        self._nu = nu
        self._nb = nb
        self._T = T
        self._bsz = batch_size
        self._cost = cost
        self._dynamic = dynamic
        self._barrier = barrier
        self._metric_weight = metric_weight
        self._slack_weight = slack_weight
        self._min_iter_nums = min_iter_nums
        self._max_iter_nums = max_iter_nums
        self._max_reg_nums = max_reg_nums
        self._qp_reg_init = qp_reg_init
        self._qp_reg_max = qp_reg_max
        self._reg_factor = reg_factor
        self._ls_alpha_init = ls_alpha_init
        self._ls_max_num = ls_max_num
        self._ls_decay_rate = ls_decay_rate
        self._two_order_mode = two_order_mode
        self._device = device
        self._dtype = dtype
        self._qp_config = [{'eps': qc[0], 'maxIter': qc[1]} for qc in qp_config]

        self._ntau = nx + nu
        self._ng = 2 * (nb + nu)
        self._nd = nb + 2 * nu
        self._nv = self._ntau + nb
        self._taudim = (T + 1) * self._ntau
        self._slackdim = T * nb
        self._vardim = self._taudim + self._slackdim
        
        self._buffer_matrix(umin, umax)
        self.reset()

    def forward(self, x0: Tensor, params: Optional[Dict]=None) -> Tuple[Tensor, SQPStatus]:
        '''
        Arguments:
            - x0[b, nx]: initial state
            - params: other parameters
        '''
        if not (x0.device == self._device and x0.dtype == self._dtype): raise ValueError(f'device and dtype of x is {x0.device} and {x0.dtype} respectively, no match DiffMPC-CBFs device {self._device} and dtype {self._dtype}.')
        if x0.ndimension() == 1: x0 = x0.unsqueeze(0) # (nx, ) --> (1, nx)
        params = self._preprocess_params(params)
        self._status  = torch.full((self._bsz, ), SQPStatus.INIT.value, dtype=torch.long, device=self._device)
        self._qp_regs = self._qp_reg_init * self._ones(self._bsz)
        self._slow_counts = self._zeros(self._bsz)
        self._zdn_prev = torch.full((self._bsz, ), float('inf'), device=self._device, dtype=self._dtype)

        with torch.no_grad():
            self._reconstruct(x0, params)

            # MAIN LOOP
            i: int = 0
            while i < self._max_iter_nums:
                # check which working
                working: Tensor = (self._status == SQPStatus.INIT.value) | (self._status == SQPStatus.NEXT_SQP.value)
                if not working.any():
                    break
                
                for retry in range(self._max_reg_nums):
                    dveq_qp, dvneq_qp = self._forward(retry, x0, params, working)

                    working = self._status == SQPStatus.RETRY_REG.value
                    if not working.any():
                        break
                else:
                    self._status[working] = SQPStatus.LINE_SEARCH_FAILED.value
                
                if (self._status != SQPStatus.NEXT_SQP.value).all():
                    break
                i += 1
            else:
                self._status[self._status == SQPStatus.NEXT_SQP.value] = SQPStatus.MAX_ITERATIONS.value
                kkt_ok, stat_ok = self._check_nlp_kkt(dveq_qp, dvneq_qp)

        # Converged
        converged: Tensor = (self._status == SQPStatus.CONVERGED.value)
        zeta_final = self._zeta.detach().view(self._bsz, -1)[:, :self._vardim].clone() # (b, vd)

        if converged.any():
            zeta_delta, _, _ = self._solve_qp_subproblem(self._zeta.detach(), x0, params)
            small = zeta_delta.norm(float('inf'), dim=-1) < 1e-3
            accept = converged & small
            zeta_final[accept] = zeta_final[accept] + zeta_delta[accept]
            self._status[converged & ~small] = SQPStatus.FAILED.value
        
        self._Q = self._Q.detach().clone()
        self._p = self._p.detach().clone()
        self._A = self._A.detach().clone()
        self._b = self._b.detach().clone()
        self._G = self._G.detach().clone()
        self._q = self._q.detach().clone()
        self._get2Dview()
        self._first_forward = False
        return zeta_final, self._status

    def _forward(self, retry: int, x0: Tensor, params: Optional[Dict], working: Tensor) -> Tuple[Tensor, Tensor]:
        # Step1: Solve the Sub QP problem
        zeta_delta, dveq_qp, dvneq_qp = self._solve_qp_subproblem(self._zeta, x0, params)
        zeta_deltaw = F.pad(zeta_delta, (0, self._nb), mode='constant', value=0).view(self._bsz, self._T+1, self._nv)
        
        pf_ok = self._check_primal_feasibility()
        kkt_ok, stat_ok = self._check_nlp_kkt(dveq_qp, dvneq_qp, zeta_delta)
        step_ok = zeta_delta.norm(float('inf'), dim=-1) < 1e-3
        metric_dir = self._metricfunc_direct(zeta_delta, dveq_qp, dvneq_qp)
        accepts, alphas = self._line_search(zeta_deltaw, dveq_qp, dvneq_qp, x0, params)

        # all cases
        can_retry  = (retry < self._max_reg_nums-1) * (self._qp_regs < self._qp_reg_max) # (b, )
        converged  = working & pf_ok & kkt_ok & step_ok
        no_descent = working & ~converged & (metric_dir >= 0)
        search     = working & ~converged & ~no_descent
        unit       = search & accepts & (alphas >= 1.0 - 1e-8)
        retry_reg  = (no_descent | (search & ~unit)) & can_retry
        short      = search & ~unit & ~can_retry & accepts
        almost     = search & ~unit & ~can_retry & ~accepts & pf_ok & stat_ok & step_ok
        failed     = search & ~unit & ~can_retry & ~accepts & ~almost

        take = unit | short # (b, )
        self._zetav[take] += alphas[take].unsqueeze(-1) * zeta_delta[take]
        self._dveqv[take] = dveq_qp[take]
        self._dvneqv[take] = dvneq_qp[take]
        self._adp_reg(unit, zeta_delta, pf_ok)

        bump = retry_reg # (b, )
        self._qp_regs[bump] = torch.clamp(self._qp_regs[bump] * self._reg_factor, max=self._qp_reg_max)
        
        # set status
        self._status[converged | almost] = SQPStatus.CONVERGED.value
        self._status[retry_reg] = SQPStatus.RETRY_REG.value
        self._status[no_descent & ~can_retry & ~pf_ok] = SQPStatus.NEED_RESTORE.value
        self._status[no_descent & ~can_retry & pf_ok] = SQPStatus.NON_DESCENT.value
        self._status[take] = SQPStatus.NEXT_SQP.value
        self._status[failed] = SQPStatus.FAILED.value
        return dveq_qp, dvneq_qp
        
    def reset(self):
        self._first_forward: bool = True
        self._first_one: bool = True
        self._first_two: bool = True
        self._first_one_tmp: bool = True
        self._first_two_tmp: bool = True
        self._zeta.zero_()
        self._dvneq.zero_()
        self._dveq.zero_()

    def _solve_qp_subproblem(self, zeta: Tensor, x0: Tensor, params: Optional[Dict]) -> Tuple[Tensor, Tensor, Tensor]:
        self._update_zero_order_term(zeta, x0, params)
        self._update_one_order_term(zeta, params)
        self._update_two_order_term(zeta, self._dveq, self._dvneq, params)
        self._get2Dview()
        
        _Qv = self._Qv.clone()
        _pv = self._pv.clone()
        _Gv = self._Gv.clone()
        _qv = self._qv.clone()
        _Av = self._Av.clone()
        _bv = self._bv.clone()
        # reg Q
        # self._regularize_hessian(_Qv)
        # _Qv = _Qv + 0.1 * self._cQI[:self._vardim, :self._vardim]
        # (b, vd, vd) + (vd, vd)
        _Qv = _Qv + self._qp_regs.unsqueeze(-1).unsqueeze(-1) * self._cQI[:self._vardim, :self._vardim].unsqueeze(0)
        # normalization
        scale_g = torch.sqrt(_Gv.square().sum(2) + _qv.square()).clamp_min(1e-8).detach() # (b, gd)
        scale_a = torch.sqrt(_Av.square().sum(2) + _bv.square()).clamp_min(1e-8).detach() # (b, xd)
        _Gs = _Gv / scale_g.unsqueeze(-1)
        _qs = _qv / scale_g
        _As = _Av / scale_a.unsqueeze(-1)
        _bs = _bv / scale_a
        indexs = self._arange(0, self._bsz)
        qp_nok = self._ones(self._bsz).to(torch.bool)
        _zeta_delta = self._zeros(self._bsz, self._vardim)
        _dveq_qp = self._zeros(self._bsz, (self._T+1) * self._nx)
        _dvneq_qp = self._zeros(self._bsz, self._T * self._ng)

        for qc in self._qp_config:
            if not qp_nok.any():
                break
            eps, maxIter = qc.get('eps'), qc.get('maxIter')
            zeta_delta, dveq_qp, dvneq_qp = QPFunction(eps=eps, verbose=0, notImprovedLim=maxIter, maxIter=maxIter)(_Qv[qp_nok], _pv[qp_nok], _Gs[qp_nok], _qs[qp_nok], _As[qp_nok], _bs[qp_nok])
            zeta_delta = cast(Tensor, zeta_delta); dveq_qp = cast(Tensor, dveq_qp); dvneq_qp = cast(Tensor, dvneq_qp)
            # zeta_delta, dveq_qp, dvneq_qp = self._process_qp_result(zeta_delta, dveq_qp, dvneq_qp)
            dveq_qp = dveq_qp / scale_a[qp_nok]
            dvneq_qp = dvneq_qp / scale_g[qp_nok]

            # Preserve full batch order and autograd across selective retries.
            ids = indexs[qp_nok].long()
            _zeta_delta = _zeta_delta.index_copy(0, ids, zeta_delta)
            _dveq_qp = _dveq_qp.index_copy(0, ids, dveq_qp)
            _dvneq_qp = _dvneq_qp.index_copy(0, ids, dvneq_qp)

            # check
            with torch.no_grad():
                slack_qp = _qv[qp_nok] - bmv(_Gv[qp_nok], zeta_delta) # (bq, gd)
                r_eq = (bmv(_Av[qp_nok], zeta_delta) - _bv[qp_nok]).norm(float('inf'), dim=-1) # (bq,)
                r_neq = (bmv(_Gv[qp_nok], zeta_delta) - _qv[qp_nok]).clamp_min(0.0).norm(float('inf'), dim=-1)
                stat = (bmv(_Qv[qp_nok], zeta_delta) + _pv[qp_nok] + bmv(_Av[qp_nok].permute(0, 2, 1), dveq_qp) + bmv(_Gv[qp_nok].permute(0, 2, 1), dvneq_qp)).norm(float('inf'), dim=-1) # (bq, )
                r_dv = (-dvneq_qp).clamp_min(0.0).norm(float('inf'), dim=-1) # (bq, )
                r_cp = (dvneq_qp * slack_qp).norm(float('inf'), dim=-1) # (bq, )
                
                qp_ok_idx = (torch.isfinite(zeta_delta)).all(-1) & \
                            (torch.isfinite(dveq_qp)).all(-1) & \
                            (torch.isfinite(dvneq_qp)).all(-1) & \
                            (r_eq < 1e-4) & \
                            (r_neq < 1e-2) & \
                            (stat < 1e-2 * (self._qp_regs[qp_nok] + 1)) & \
                            (r_dv < 1e-3) & \
                            (r_cp < 10)

                nxt = qp_nok.clone()
                nxt[indexs[qp_nok][qp_ok_idx]] = False
            qp_nok = nxt

        if qp_nok.any():
            raise RuntimeError((
                'QP solve failed. Var Tables:\n'
                f'r_eq: {r_eq}\n'
                f'r_neq: {r_neq}\n'
                f'stat: {stat}\n'
                f'r_dv: {r_dv}\n'
                f'r_cp: {r_cp}\n'
            ))
        return _zeta_delta, _dveq_qp, _dvneq_qp

    def _check_primal_feasibility(self) -> Tensor:
        r_eq = (-self._bv).norm(float('inf'), dim=-1) # (b, )
        r_neq = (-self._qv).clamp_min(0.0).norm(float('inf'), dim=-1) # (b, )
        pf_ok = (r_eq < 1e-3) & \
                (r_neq < 1e-3)
        return pf_ok  # (b, )

    def _check_nlp_kkt(self, dveqv: Tensor, dvneqv: Tensor, zeta_delta: Optional[Tensor]=None) -> Tuple[Tensor, Tensor]:
        stat = (self._pv + bmv(self._Av.permute(0, 2, 1), dveqv) + bmv(self._Gv.permute(0, 2, 1), dvneqv)).norm(float('inf'), dim=-1) # (b, )
        r_dv = (-dvneqv).clamp_min(0.0).norm(float('inf'), dim=-1) # (b, )
        r_cp = (dvneqv * self._qv).norm(float('inf'), dim=-1) # (b, )

        if zeta_delta is None:
            stat_ok = (stat < 1e-3 * (1 + self._qp_regs))
        else:
            damp = (bmv(self._Qv, zeta_delta) + self._qp_regs.unsqueeze(-1) * zeta_delta).norm(float('inf'), dim=-1)
            stat_ok = stat <= damp + 1e-3

        kkt_ok  = stat_ok & \
                  (r_dv < 1e-3) & \
                  (r_cp < 10)
        return kkt_ok, stat_ok

    def _line_search(self, zeta_delta: Tensor, dveq: Tensor, dvneq: Tensor, x0: Tensor, params: Optional[Dict]) -> Tuple[Tensor, Tensor]:
        _alphas: Tensor = self._ls_alpha_init * self._ones(self._bsz)
        accepts: Tensor = torch.zeros(self._bsz, dtype=torch.bool, device=self._device)
        _metric_curr = self._metricfunc(self._zeta, dveq, dvneq, x0, params) # (b, )
        
        for j in range(self._ls_max_num):
            pending = ~accepts
            if not pending.any():
                break

            _zeta_tmp = self._zeta + _alphas.unsqueeze(-1).unsqueeze(-1) * zeta_delta
            _metric_tmp = self._metricfunc(_zeta_tmp, dveq, dvneq, x0, params, mode='temp', frozen=True) # (b, )
            
            ok = pending & (_metric_tmp - _metric_curr <= 1e-6) # (b, )
            accepts = accepts | ok
            _alphas = torch.where(pending & ~ok, _alphas * self._ls_decay_rate, _alphas)
        return accepts, _alphas

    def _metricfunc(self, zeta: Tensor, dveq: Tensor, dvneq: Tensor, x0: Tensor, params: Optional[Dict], mode: str='main', frozen: bool=False) -> Tensor:
        '''
        Arguments:
            - zeta[b, T+1, nv]
            - dveq[b, T+1, nx]
            - dvneq[b, T, ng]
        '''
        if mode == 'main':
            _bv, _qv = self._bv, self._qv
        elif mode == 'temp':
            self._update_zero_order_term(zeta, x0, params, 'temp')
            _bv, _qv = self._btmpv, self._qtmpv
        else:
            raise NameError('mode must include two options: [main, temp.]')
        
        metric = self._zeros(self._bsz)
        # is frozen context
        ctpm = params.get('cost')
        if frozen: ctpm = {'frozen': True, **ctpm}
        rho1, rho2 = self._slack_weight
        weq, wneq = self._metric_weight

        # cost
        metric += self._cost.get_cost(zeta[..., :self._ntau], self._tcon(ctpm, 'full')).squeeze(-1).sum(1) # (b, )
        slack = zeta[..., self._ntau:]
        metric += rho1 * slack.sum(dim=(1, 2)) + rho2/2 * slack.square().sum(dim=(1, 2)) # (b, )

        # equation
        metric += (1.1 * dveq.norm(float('inf'), dim=-1)).clamp_min(weq) * (-_bv).norm(1, dim=-1)
        metric += (1.1 * dvneq.norm(float('inf'), dim=-1)).clamp_min(wneq) * (-_qv).clamp_min(0.0).norm(1, dim=-1)
        return metric
    
    def _metricfunc_direct(self, zeta_delta: Tensor, dveq: Tensor, dvneq: Tensor) -> Tensor:
        weq, wneq = self._metric_weight
        _weq = (1.1 * dveq.norm(float('inf'), dim=-1)).clamp_min(weq) # (b, )
        _wneq = (1.1 * dvneq.norm(float('inf'), dim=-1)).clamp_min(wneq) # (b, )

        sign_eq = ((-self._bv >= 0).to(self._dtype) - 0.5)
        viol = (-self._qv > 0).to(self._dtype)
        # _pv: (b, vd) * zd: (b, vd), _bv: (b, xd) @ D: (b, xd)
        metric_dir: Tensor = (self._pv * zeta_delta).sum(-1) + \
        _weq * 2 * (sign_eq * bmv(self._Av, zeta_delta)).sum(-1) + \
        _wneq * (viol * bmv(self._Gv, zeta_delta)).sum(-1)
        return metric_dir # (b, )

    def _adp_reg(self, unit: Tensor, zeta_delta: Tensor, pf_ok: Tensor):
        zdn = zeta_delta.norm(float('inf'), dim=-1)
        large = unit & (zdn > 1e-1)
        slow  = unit & ~large & pf_ok & (zdn >= 1e-3) & (zdn > 0.9*self._zdn_prev) & (self._qp_regs < 1e2)
        other = unit & ~large & ~slow

        self._qp_regs[large] = torch.clamp(self._qp_regs[large] / self._reg_factor, min=self._qp_reg_init)
        self._slow_counts[large] = 0
        self._slow_counts[slow] += 1
        grown = slow & (self._slow_counts >= 3)
        self._qp_regs[grown] = torch.clamp(self._qp_regs[grown] * self._reg_factor, max=1e2)
        self._slow_counts[grown] = 0
        self._slow_counts[other] = 0
        self._zdn_prev[unit] = zdn[unit]
        
    def _reconstruct(self, x0: Tensor, params: Optional[Dict]):
        dypm: Dict = params.get('dynamic')
        brpm: Dict = params.get('barrier')
        gamma: float = brpm.get('gamma')[0]
        self._zeta[:, 0, :self._nx] = x0
        self._zeta[:, :self._T-1, self._nx: self._ntau] = self._zeta[:, 1:self._T, self._nx: self._ntau].clamp(self._umin, self._umax)
        # rollout
        for t in range(self._T):
            self._zeta[:, t+1, :self._nx].copy_(self._dynamic.forward(self._zeta[:, t, :self._ntau].unsqueeze(1), self._tcon(dypm, t)).squeeze(1))
            g_cbf = self._barrier.forward(self._zeta[:, t+1, :self._nx].unsqueeze(1), self._tcon(brpm, t+1)) - \
            (1-gamma) * self._barrier.forward(self._zeta[:, t, :self._nx].unsqueeze(1), self._tcon(brpm, t))
            self._zeta[:, t, self._ntau:] = (-g_cbf.squeeze(1)).clamp_min(0.0) + 1e-3
        
        if not self._first_forward:
            self._dveq.zero_()
            self._dvneq.zero_()

    def _update_zero_order_term(self, _zeta: Tensor, x0: Tensor, params: Optional[Dict], mode: str='main'):
        '''
        mode: 'main', 'temp'
        '''
        dypm: Dict = params.get('dynamic')
        brpm: Dict = params.get('barrier')
        gamma: float = brpm.get('gamma')[0]
        if mode == 'main':
            _b, _q = self._b, self._q
        elif mode == 'temp':
            _b, _q = self._btmp, self._qtmp

        u = _zeta[:, self._tdx, self._nx: self._ntau] # (b, T, nu)
        _slack = _zeta[:, self._tdx, self._ntau:] # (b, T, nb)

        # get b
        _b[:, 0] = _zeta[:, 0, :self._nx] - x0 # (b, nx)
        _b[:, self._tdx+1] = _zeta[:, self._tdx+1, :self._nx] - self._dynamic.forward(_zeta[:, self._tdx, :self._ntau], self._tcon(dypm))
        
        # get q
        _q[..., :self._nb] = self._barrier.forward(_zeta[:, self._tdx+1, :self._nx], self._tcon(brpm, 'next')) \
                           - (1-gamma) * self._barrier.forward(_zeta[:, self._tdx, :self._nx], self._tcon(brpm)) + _slack # (b, T, nb)
        _q[..., self._nb: self._nd] = torch.concat([
            u - self._umin, # (b, T, nu)
            self._umax - u, # (b, T, nu)
        ], dim=-1) # (b, T, 2*nu)
        _q[..., self._nd:] = _slack

    def _update_one_order_term(self, _zeta: Tensor, params: Optional[Dict], mode: str='main'):
        '''
        mode: 'main', 'temp'
        '''
        ctpm: Dict = params.get('cost')
        dypm: Dict = params.get('dynamic')
        brpm: Dict = params.get('barrier')
        gamma: float = brpm.get('gamma')[0]
        rho1, rho2 = self._slack_weight

        if mode == 'main':
            _p, _A, _G = self._p, self._A, self._G
            _first_one = self._first_one
        elif mode == 'temp':
            _p, _A, _G = self._ptmp, self._Atmp, self._Gtmp
            _first_one = self._first_one_tmp

        _p[..., :self._ntau] = self._cost.get_cost(_zeta[..., :self._ntau], self._tcon(ctpm, 'full'), order=1).squeeze(2) # (b, T+1, ntau)
        _p[:, self._T, self._nx: self._ntau] = 0.0
        # csO: (T, nb)
        _p[:, self._tdx, self._ntau:] = rho1 * self._csO + rho2 * _zeta[:, self._tdx, self._ntau:] # (b, T, nb)

        # equation jacobian
        _A[:, self._tdx+1, :, self._tdx, :self._ntau] = self._dynamic.forward(_zeta[:, self._tdx, :self._ntau], self._tcon(dypm), order=1).permute(1, 0, 2, 3) # (b, T, nx, ntau)
        _A[:, self._tf, :, self._tf, :self._ntau] = -self._cx.T # (b, T+1, nx, ntau)
        
        # inequation jacobian
        # D: (b, T, nb, nx) @ cx.T: (nx, ntau), cu.T: (nu, ntau)
        _G[:, self._tdx, :self._nb, self._tdx, :self._ntau] = ((1-gamma) * self._barrier.forward(_zeta[:, self._tdx, :self._nx], self._tcon(brpm), order=1) @ self._cx.T).permute(1, 0, 2, 3)
        _G[:, self._tdx, :self._nb, self._tdx+1, :self._ntau] = (-self._barrier.forward(_zeta[:, self._tdx+1, :self._nx], self._tcon(brpm, 'next'), order=1) @ self._cx.T).permute(1, 0, 2, 3)
        _G[:, self._tdx, self._nb: self._nd, self._tdx, :self._ntau] = torch.concat([-self._cu.T, self._cu.T], dim=0) # (b, T, nu, ntau)

        if _first_one:
            # csI: (T, nb, T, nb)
            _G[..., :self._nb, :self._T, self._ntau:] = -self._csI # (b, T, nb, T, nb)
            _G[..., self._nd:, :self._T, self._ntau:] = -self._csI # (b, T, nb, T, nb)
            if mode == 'main':
                self._first_one = False
            elif mode == 'temp':
                self._first_one_tmp = False

    def _update_two_order_term(self, _zeta: Tensor, dveq: Tensor, dvneq: Tensor, params: Optional[Dict], mode: str='main'):
        '''
        mode: 'main', 'temp'
        '''
        ctpm: Dict = params.get('cost')
        dypm: Dict = params.get('dynamic')
        brpm: Dict = params.get('barrier')
        gamma: float = brpm.get('gamma')[0]
        rho2 = self._slack_weight[1]

        if mode == 'main':
            _Q = self._Q
            _first_two = self._first_two
        elif mode == 'temp':
            _Q = self._Qtmp
            _first_two = self._first_two_tmp

        _Q[:, self._tf, :self._ntau, self._tf, :self._ntau] = self._cost.get_cost(_zeta[:, self._tf, :self._ntau], self._tcon(ctpm, 'full'), order=2).squeeze(2).permute(1, 0, 2, 3) # (b, T+1, ntau, ntau)

        if self._two_order_mode == 'full':
            # equation dual varible
            # dveq: (b, T, nx) @ D: (b, T, nx, ntau, ntau)
            _Q[:, self._tdx, :self._ntau, self._tdx, :self._ntau] += \
            (dveq[:, self._tdx+1].unsqueeze(-1).unsqueeze(-1) * self._dynamic.forward(_zeta[:, self._tdx, :self._ntau], self._tcon(dypm), order=2)).sum(dim=2).permute(1, 0, 2, 3) # (b, T, ntau, ntau)
            # inequation dual varible
            coeff = torch.concat([
                (1-gamma) * dvneq[:, 0, :self._nb].unsqueeze(1), # (b, 1, nb)
                -dvneq[:, :self._T-1, :self._nb] + (1-gamma) * dvneq[:, 1:self._T, :self._nb], # (b, T-1, nb)
                -dvneq[:, self._T-1, :self._nb].unsqueeze(1), # (b, 1, nb)
            ], dim=1).unsqueeze(-1).unsqueeze(-1) # (b, T+1, nb, 1, 1)
            # cx: (ntau, nx) @ B: (b, T+1, nb, nx, nx) @ cx.T: (nx, ntau) -> (b, T+1, nb, ntau, ntau)
            _Q[:, self._tf, :self._ntau, self._tf, :self._ntau] += \
            (coeff * (self._cx @ self._barrier.forward(_zeta[:, self._tf, :self._nx], self._tcon(brpm, 'full'), order=2) @ self._cx.T)).sum(dim=2).permute(1, 0, 2, 3) # (b, T+1, ntau, ntau)

        _Q[:, self._T, self._nx: self._ntau, self._T, :] = 0.0 # (b, nu, nv)
        _Q[:, self._T, :, self._T, self._nx: self._ntau] = 0.0 # (b, nv, nu)
        # cuI: (nu, nu)
        _Q[:, self._T, self._nx: self._ntau, self._T, self._nx: self._ntau] = 1e-3 * self._cuI # (b, nu, nu)

        # only once
        if _first_two:
            # csI: (T, nb, T, nb)
            _Q[:, :self._T, self._ntau:, :self._T, self._ntau:] = rho2 * self._csI # (b, T, nb, T, nb)
            if mode == 'main':
                self._first_two = False
            elif mode == 'temp':
                self._first_two_tmp = False

    def _regularize_hessian(self, H: Tensor) -> float:
        _H = H.clone()
        _H = 0.5 * (_H + _H.T)
        if not torch.isfinite(_H).all():
            raise RuntimeError('Non-finite Hessian detected.')

        reg: float = 0.0
        for _ in range(self._max_reg_nums):
            Q = _H + reg * self._cQI[:self._vardim, :self._vardim]
            _, info = torch.linalg.cholesky_ex(Q, check_errors=False)
            if (info == 0).all():
                break
            reg = self._reg_init if reg == 0.0 else reg * self._reg_factor
            if reg > self._qp_reg_max:
                raise RuntimeError(f'No right reg find. now reg_max={self._qp_reg_max:e}')
        H.copy_(Q)
        return reg

    def _get2Dview(self):
        _vdim = (self._T+1) * self._nv
        _xdim = (self._T+1) * self._nx
        _gdim = self._T * self._ng
        self._zetav = self._zeta.view(self._bsz, _vdim)
        self._Qv = self._Q.view(self._bsz, _vdim, _vdim)
        self._pv = self._p.view(self._bsz, _vdim)
        self._Av = self._A.view(self._bsz, _xdim, _vdim)
        self._bv = self._b.view(self._bsz, _xdim)
        self._Gv = self._G.view(self._bsz, _gdim, _vdim)
        self._qv = self._q.view(self._bsz, _gdim)
        self._dveqv = self._dveq.view(self._bsz, _xdim)
        self._dvneqv = self._dvneq.view(self._bsz, _gdim)
        # tmp
        self._Qtmpv = self._Qtmp.view(self._bsz, _vdim, _vdim)
        self._ptmpv = self._ptmp.view(self._bsz, _vdim)
        self._Atmpv = self._Atmp.view(self._bsz, _xdim, _vdim)
        self._btmpv = self._btmp.view(self._bsz, _xdim)
        self._Gtmpv = self._Gtmp.view(self._bsz, _gdim, _vdim)
        self._qtmpv = self._qtmp.view(self._bsz, _gdim)

        # getitem
        self._zetav = self._zetav[:, :self._vardim]
        self._Qv = self._Qv[:, :self._vardim, :self._vardim]
        self._pv = self._pv[:, :self._vardim]
        self._Av = self._Av[..., :self._vardim]
        self._Gv = self._Gv[..., :self._vardim]
        # tmp
        self._Qtmpv = self._Qtmpv[:, :self._vardim, :self._vardim]
        self._ptmpv = self._ptmpv[:, :self._vardim]
        self._Atmpv = self._Atmpv[..., :self._vardim]
        self._Gtmpv = self._Gtmpv[..., :self._vardim]

    def _preprocess_params(self, params: Optional[Dict]=None) -> Dict:
        if params is None: params = dict()
        for key in ['cost', 'dynamic', 'barrier']:
            if key not in params: params[key] = dict()
        return params

    def _process_qp_result(self, *vs: Tensor) -> List[Tensor]:
        return [v.flatten() for v in vs]

    def _tcon(self, params: Dict[str, Any], t: Optional[Union[int, str]]=None) -> Dict[str, Any]:
        '''
        t options: 'curr', 'next', 'full', any int and None
        '''
        if t is None or t == 'curr':
            _t = self._tdx
        elif t == 'next':
            _t = self._tdx + 1
        elif t == 'full':
            _t = self._tf
        elif isinstance(t, int):
            _t = t * self._t
        else:
            raise ValueError('param of t not in option list.')
        return {**params, **{'t': (_t, None)}}

    def tcon(self, params: Dict[str, Any], t: Optional[Union[int, str]]=None) -> Dict[str, Any]:
        return self._tcon(params, t)

    def _buffer_matrix(self, umin: Tensor, umax: Tensor):
        _vdim = (self._T+1) * self._nv
        self._zeta: Tensor
        self._dveq: Tensor
        self._dvneq: Tensor
        self._umin: Tensor
        self._umax: Tensor
        self._Q: Tensor
        self._p: Tensor
        self._A: Tensor
        self._b: Tensor
        self._G: Tensor
        self._q: Tensor
        self._cx: Tensor
        self._cu: Tensor
        self._csO: Tensor
        self._csI: Tensor
        self._cuI: Tensor
        self._cQI: Tensor
        self._tdx: Tensor
        self._tf: Tensor
        self._t: Tensor

        # register
        self.register_buffer('_zeta', self._zeros(self._bsz, self._T+1, self._nv), persistent=False)
        self.register_buffer('_dveq', self._zeros(self._bsz, self._T+1, self._nx), persistent=False)
        self.register_buffer('_dvneq', self._zeros(self._bsz, self._T, self._ng), persistent=False)
        self.register_buffer('_umin', umin, persistent=False)
        self.register_buffer('_umax', umax, persistent=False)
        
        self.register_buffer('_Q', self._zeros(self._bsz, self._T+1, self._nv, self._T+1, self._nv), persistent=False)
        self.register_buffer('_p', self._zeros(self._bsz, self._T+1, self._nv), persistent=False)
        self.register_buffer('_A', self._zeros(self._bsz, self._T+1, self._nx, self._T+1, self._nv), persistent=False)
        self.register_buffer('_b', self._zeros(self._bsz, self._T+1, self._nx), persistent=False)
        self.register_buffer('_G', self._zeros(self._bsz, self._T, self._ng, self._T+1, self._nv), persistent=False)
        self.register_buffer('_q', self._zeros(self._bsz, self._T, self._ng), persistent=False)

        self.register_buffer('_cx', self._eye(self._ntau, self._nx), persistent=False)
        self.register_buffer(
            '_cu',
            torch.concat([self._zeros(self._nx, self._nu), self._eye(self._nu)], dim=0),
            persistent=False,
        ) # (ntau, nu)
        self.register_buffer('_csO', self._ones(self._T, self._nb), persistent=False)
        self.register_buffer('_csI', self._eye(self._slackdim).view(self._T, self._nb, self._T, self._nb), persistent=False)
        self.register_buffer('_cuI', self._eye(self._nu), persistent=False)
        self.register_buffer('_cQI', self._eye(_vdim), persistent=False)
        self.register_buffer('_tdx', self._arange(0, self._T), persistent=False)
        self.register_buffer('_tf', self._arange(0, self._T+1), persistent=False)
        self.register_buffer('_t', torch.ones(1, device=self._device, dtype=torch.int), persistent=False)

        # tmp matrix
        self._Qtmp: Tensor
        self._ptmp: Tensor
        self._Atmp: Tensor
        self._btmp: Tensor
        self._Gtmp: Tensor
        self._qtmp: Tensor
        
        self.register_buffer('_Qtmp', self._zeros(self._bsz, self._T+1, self._nv, self._T+1, self._nv), persistent=False)
        self.register_buffer('_ptmp', self._zeros(self._bsz, self._T+1, self._nv), persistent=False)
        self.register_buffer('_Atmp', self._zeros(self._bsz, self._T+1, self._nx, self._T+1, self._nv), persistent=False)
        self.register_buffer('_btmp', self._zeros(self._bsz, self._T+1, self._nx), persistent=False)
        self.register_buffer('_Gtmp', self._zeros(self._bsz, self._T, self._ng, self._T+1, self._nv), persistent=False)
        self.register_buffer('_qtmp', self._zeros(self._bsz, self._T, self._ng), persistent=False)
        self._get2Dview()

    def to(self, device: Optional[torch.device]=None, dtype: Optional[torch.dtype]=None):
        if device is not None: self._device = device
        if dtype is not None: self._dtype = dtype
        res = super().to(device, dtype)
        self._get2Dview()
        return res
    
    def _zeros(self, *size): return torch.zeros(size, device=self._device, dtype=self._dtype)
    def _ones(self, *size): return torch.ones(size, device=self._device, dtype=self._dtype)
    def _eye(self, n: int, m: Optional[int]=None):
        if m is not None: return torch.eye(n, m, device=self._device, dtype=self._dtype)
        else: return torch.eye(n, device=self._device, dtype=self._dtype)
    def _arange(self, start: int, end: int): return torch.arange(start, end, device=self._device, dtype=torch.int)
    def _tensor(self, v): return torch.as_tensor(v, device=self._device, dtype=self._dtype)