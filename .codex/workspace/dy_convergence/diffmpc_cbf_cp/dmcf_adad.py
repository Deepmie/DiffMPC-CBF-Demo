from .newton import corrected_search, reduced_curvature
from . import Cost, Dynamic, Barrier
from .base import SQPStatus, SystemParams, EMPTYPARAM
from .utils import *
import torch
import torch.nn.functional as F
from torch import Tensor
import torch.nn as nn
from typing import List, Dict, Tuple, Optional, Union, Any, cast
from .base.batched_qp import solve_qp, ImplicitStep
from copy import deepcopy

class DmcfAdad(nn.Module):
    def __init__(
        self,
        nx: int,
        nu: int,
        nb: int,
        T: int,
        m: int,
        max_batch_size: int,
        cost: Cost,
        dynamic: Dynamic,
        barrier: Barrier,
        umin: Tensor, # (nu, )
        umax: Tensor,
        metric_weight: List[float] = [10.0, 5.0],
        slack_weight: List[float] = [10, 10],
        min_iter_nums: int = 2,
        max_iter_nums: int = 80,
        max_reg_nums: int = 8,
        qp_reg_init: float = 1e-4,
        qp_reg_max: float = 1e3,
        reg_factor: float = 10.0,
        qp_config: Tuple[Tuple[float, int], ...] = ((1e-6, 40), ),
        ls_alpha_init: float =1.0,
        ls_max_num: int = 10,
        ls_decay_rate: float = 0.5,
        two_order_mode: str = 'heading', # 'heading', 'reduced', 'none'
        dynamic_hidden: str = 'use', # 'use', 'nouse'
        device: torch.device = torch.device('cpu'),
        dtype: torch.dtype = torch.float32,
        qp_objective_scale: float = 1.0,
        qp_retry_scale: Optional[float] = None,
        return_checked_iterate: bool = False,
        restart_reg: Optional[float] = None,
        correction: str = 'off',  # 'off', 'dynamics', 'active'
    ):
        super().__init__()
        if not 0 < qp_objective_scale < float('inf'):
            raise ValueError("qp_objective_scale must be positive and finite")
        if correction not in ('off', 'dynamics', 'active'):
            raise ValueError("Unknown line search correction")
        if correction == 'active' and two_order_mode != 'reduced':
            raise ValueError("Active correction requires reduced curvature")
        if m != 2 and (two_order_mode == 'reduced' or correction != 'off'):
            raise ValueError("These SQP options require second-order barrier constraints")
        if qp_retry_scale is not None and not 0 < qp_retry_scale < float('inf'):
            raise ValueError("qp_retry_scale must be positive and finite")
        self._qp_objective_scale = qp_objective_scale
        self._return_checked_iterate = return_checked_iterate
        if restart_reg is not None and not qp_reg_init < restart_reg <= qp_reg_max:
            raise ValueError("restart_reg must lie in (qp_reg_init, qp_reg_max]")
        self._restart_reg = restart_reg
        self._correction = correction
        self._nx = nx
        self._nu = nu
        self._nb = nb
        self._T = T
        self._m = m
        self._mbsz = max_batch_size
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
        self._dynamic_hidden = dynamic_hidden
        self._device = device
        self._dtype = dtype
        self._qp_config = [{'eps': qc[0], 'maxIter': qc[1]} for qc in qp_config]

        if qp_retry_scale is not None:
            # The QP loop retries only samples that failed the original residual tests.
            self._qp_config.append(dict(self._qp_config[-1], scale=qp_retry_scale))

        self._ntau = nx + nu
        self._ng = 2 * (2*nb + nu)
        self._nd = 2*nb + 2 * nu
        self._nv = self._ntau + 2*nb
        self._Tm = self._T+1-self._m
        self._taudim = (T + 1) * self._ntau
        self._slackdim = (T + 1) * (2*nb)
        self._vardim = self._taudim + self._slackdim
        
        self._buffer_matrix(umin, umax)
        self.reset()

    def forward(self, x0: Tensor, params: SystemParams=EMPTYPARAM, env_ids: Optional[ndarray]=None) -> Tuple[Tensor, Tensor]:
        '''
        Arguments:
            - x0[b, nx]: initial state
            - params: other parameters
        '''
        if not (x0.device == self._device and x0.dtype == self._dtype): raise ValueError(f'device and dtype of x is {x0.device} and {x0.dtype} respectively, no match DiffMPC-CBFs device {self._device} and dtype {self._dtype}.')
        if x0.ndimension() == 1: x0 = x0.unsqueeze(0) # (nx, ) --> (1, nx)
        self._bsz: int
        setattr(self, '_bsz', x0.shape[0])
        if env_ids is None:
            env_ids = self._arange(0, self._bsz)
        else:
            env_ids = self._tensor(env_ids).to(torch.long)
        
        with torch.no_grad(): # re construct state and control
            self._zeta[:self._bsz] = self._zeta_cache[env_ids]
            self._reconstruct(x0, params)
        
        params = self._perception(self._zeta[:self._bsz, :, :self._ntau], params) # feed into
        
        # start alg
        self._status  = torch.full((self._bsz, ), SQPStatus.INIT.value, dtype=torch.long, device=self._device)
        self._qp_regs = self._qp_reg_init * self._ones(self._bsz)

        with torch.no_grad():
            self._reconstruct_slack(params)
            self._solution = tuple(torch.zeros_like(v)[:self._bsz] for v in (self._zetav, self._dveqv, self._dvneqv))
            initial = self._zeta[:self._bsz].clone() if self._restart_reg is not None else None
            self._run_iterations(x0, params, self._qp_reg_init)
            # Allow one extra SQP budget only for iteration-limited samples.
            # Keep the frozen cost and barrier parameters from the first solve.
            retry = self._status == SQPStatus.MAX_ITERATIONS.value
            self.restarted = retry & (self._restart_reg is not None)
            if self._restart_reg is not None and retry.any():
                state = (self._zeta[:self._bsz], self._dveq[:self._bsz], self._dvneq[:self._bsz],
                         self._qp_regs, self._status)
                saved = [value.clone() for value in state]
                state[0][retry] = initial[retry]
                state[1][retry] = 0
                state[2][retry] = 0
                self._qp_regs[retry] = self._restart_reg
                self._status[retry] = SQPStatus.INIT.value
                self._run_iterations(x0, params, self._restart_reg)
                failed = retry & (self._status != SQPStatus.CONVERGED.value)
                for value, original in zip(state, saved):
                    value[failed] = original[failed]

        if (self._status == SQPStatus.NEXT_SQP.value).any():
            raise RuntimeError(f'Failed, status: {self._status}.')

        # converged
        zeta_final = self._zeta.detach().view(self._mbsz, -1)[:self._bsz, :self._vardim].clone() # (b, vd)
        zeta_delta = self._solution[0]
        if torch.is_grad_enabled() and (self._status == SQPStatus.CONVERGED.value).any():
            zeta_delta, _, _, _ = self._solve_qp_subproblem(self._zeta.detach().clone(), x0, params, grad=True)
        if self._return_checked_iterate:
            # KKT was tested at zeta, not zeta + delta. Keep the implicit QP
            # sensitivity but do not apply an unchecked extra step in forward.
            zeta_delta = zeta_delta - zeta_delta.detach()
        zeta_final = zeta_final + zeta_delta

        # final process
        self._Q = self._Q.detach().clone()
        self._p = self._p.detach().clone()
        self._A = self._A.detach().clone()
        self._b = self._b.detach().clone()
        self._G = self._G.detach().clone()
        self._q = self._q.detach().clone()
        self._get2Dview()
        self._first_forward = False
        self._zeta_cache[env_ids] = self._zeta[:self._bsz]
        setattr(self, '_bsz', None) # remote bsz
        return zeta_final, self._status
    
    def _run_iterations(self, x0: Tensor, params: SystemParams, reg_floor: float):
        self._reg_floor = reg_floor
        for _ in range(self._max_iter_nums):
            working = (self._status == SQPStatus.INIT.value) | (self._status == SQPStatus.NEXT_SQP.value)
            if not working.any():
                return
            for retry in range(self._max_reg_nums):
                self._forward(retry, x0, params, working)
                working = self._status == SQPStatus.RETRY_REG.value
                if not working.any():
                    break
            else:
                self._status[working] = SQPStatus.LINE_SEARCH_FAILED.value
        self._status[self._status == SQPStatus.NEXT_SQP.value] = SQPStatus.MAX_ITERATIONS.value

    def _perception(self, tau: Tensor, params: SystemParams) -> SystemParams:
        '''
        Arguments:
            - tau[b, T+1, ntau]
        '''
        ctpm = params.get('cost')
        dypm = params.get('dynamic')
        brpm = params.get('barrier')
        cthid = self._cost._get_hidden(tau[..., :self._nx], self._tcon(ctpm, 'full')[0])
        params.insert('cost', 'hid', cthid, 0)

        if self._dynamic_hidden == 'use':
            dyhid = self._dynamic._get_hidden(tau[:, 0], self._tcon(dypm)[0])
            params.insert('dynamic', 'hid', dyhid, 0)
        elif self._dynamic_hidden == 'nouse':
            params.insert('dynamic', 'hid', 0.0, None)
        
        # construct barrier constraint weight
        self._gamma = self._barrier._get_gamma(tau[:, :self._T, :self._nx], self._tcon(brpm)[0]) # (b, T, nb, m)
        self._brwt: Optional[Tensor] = self._barrier.get_highorder_weight(self._gamma) # (b, nb, Tm, T+1)
        return params

    def _forward(self, retry: int, x0: Tensor, params: SystemParams, working: Tensor) -> Tuple[Tensor, Tensor]:
        zeta_delta, dveq_qp, dvneq_qp, qp_ok = self._solve_qp_subproblem(self._zeta, x0, params, grad=False, active=working)
        can_retry = (retry < self._max_reg_nums - 1) & (self._qp_regs < self._qp_reg_max)
        bad_qp = working & ~qp_ok
        self._status[bad_qp & ~can_retry] = SQPStatus.FAILED.value
        working = working & qp_ok
        zeta_deltaw = zeta_delta.view(self._bsz, self._T+1, self._nv)
        
        pf_ok = self._check_primal_feasibility()
        kkt_ok, stat_ok = self._check_nlp_kkt(dveq_qp, dvneq_qp, zeta_delta)
        step_ok = zeta_delta.norm(float('inf'), dim=-1) < 1e-3
        metric_dir = self._metricfunc_direct(zeta_delta, dveq_qp, dvneq_qp)
        converged = working & pf_ok & kkt_ok & step_ok
        
        for cached, value in zip(self._solution, (zeta_delta, dveq_qp, dvneq_qp)):
            cached.copy_(torch.where(converged.unsqueeze(-1), value, cached))
        
        search     = working & ~converged & (metric_dir < 0)
        no_descent = working & ~converged & ~search
        accepts, alphas = self._line_search(zeta_deltaw, dveq_qp, dvneq_qp, metric_dir.detach(), x0, params, search)
        
        take      = search & accepts
        unit      = take & (alphas >= 1.0 - 1e-8)
        rejected  = search & ~accepts
        retry_reg = (bad_qp | no_descent | rejected) & can_retry
        failed    = rejected & ~can_retry
        if self._correction == 'off':
            self._zetav[:self._bsz][take] += alphas[take].unsqueeze(-1) * zeta_delta[take]
        else:
            self._zeta[:self._bsz][take] = self._accepted_z[take]
        self._dveqv[:self._bsz][take] = dveq_qp[take]
        self._dvneqv[:self._bsz][take] = dvneq_qp[take]
        self._qp_regs[unit] = (self._qp_regs[unit] / self._reg_factor).clamp_min(self._reg_floor)

        bump = retry_reg | (take & (alphas <= 0.25) & (self._qp_regs < 1.0))
        self._qp_regs[bump] = torch.clamp(self._qp_regs[bump] * self._reg_factor, max=self._qp_reg_max)
        
        # set status
        self._status[converged] = SQPStatus.CONVERGED.value
        self._status[retry_reg] = SQPStatus.RETRY_REG.value
        self._status[no_descent & ~can_retry & ~pf_ok] = SQPStatus.NEED_RESTORE.value
        self._status[no_descent & ~can_retry & pf_ok] = SQPStatus.NON_DESCENT.value
        self._status[take] = SQPStatus.NEXT_SQP.value
        self._status[failed] = SQPStatus.LINE_SEARCH_FAILED.value
        return dveq_qp, dvneq_qp
        
    def reset(self, ids: Union[ndarray, Tensor, None] = None):
        self._first_forward: bool = True
        self._first_update: Dict[List] = dict()

        for mode in ['main', 'temp']:
            _fum = [True for _ in range(3)]
            self._first_update[mode] = _fum

        if ids is None:
            ids = slice(0, self._mbsz)
        
        self._zeta[ids]  = 0.0
        self._dvneq[ids] = 0.0
        self._dveq[ids]  = 0.0
        self._zeta_cache[ids] = 0.0

    def _solve_qp_subproblem(self, zeta: Tensor, x0: Tensor, params: SystemParams, grad: bool=True, active: Optional[Tensor]=None) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        pm1, pm2, pm3 = self._prepare_terms(zeta, params, orders=(0, 1, 2))
        self._update_zero_order_term(zeta, x0, pm1['dynamic'], pm1['barrier'])
        self._update_one_order_term(zeta, pm2['cost'], pm2['dynamic'], pm2['barrier'])
        self._update_two_order_term(zeta, pm3['cost'], pm3['dynamic'], pm3['barrier'], self._dveq, self._dvneq)
        self._get2Dview()
        
        _Qv = self._Qv[:self._bsz]
        _pv = self._pv[:self._bsz]
        _Gv = self._Gv[:self._bsz]
        _qv = self._qv[:self._bsz]
        _Av = self._Av[:self._bsz]
        _bv = self._bv[:self._bsz]
        if self._two_order_mode == 'reduced':
            # Freeze the Hessian correction during the implicit backward pass.
            # This avoids differentiating the eigenvectors at repeated eigenvalues.
            corrected = reduced_curvature(self, zeta, params, _Qv.detach())
            _Qv = _Qv + (corrected - _Qv.detach())
        # reg Q
        # (b, vd, vd) + (vd, vd)
        _Qv = _Qv + self._qp_regs.unsqueeze(-1).unsqueeze(-1) * self._cQI[:self._vardim, :self._vardim].unsqueeze(0)
        # normalization
        scale_g = torch.sqrt(_Gv.square().sum(2) + _qv.square()).clamp_min(1e-8).detach() # (b, gd)
        scale_a = torch.sqrt(_Av.square().sum(2) + _bv.square()).clamp_min(1e-8).detach() # (b, xd)
        _Gs = _Gv / scale_g.unsqueeze(-1)
        _qs = _qv / scale_g
        _As = _Av / scale_a.unsqueeze(-1)
        _bs = _bv / scale_a

        if grad:
            keep: Tensor = self._status == SQPStatus.CONVERGED.value
            zeta_delta, dveq_qp, dvneq_qp = self._solution

            if keep.any():
                step = ImplicitStep.apply(_Qv[keep], _pv[keep], _Gs[keep], _qs[keep], _As[keep], _bs[keep], zeta_delta[keep], (dveq_qp * scale_a)[keep], (dvneq_qp * scale_g)[keep])
                zeta_delta = zeta_delta.clone()
                zeta_delta[keep] = step
            return zeta_delta, dveq_qp, dvneq_qp, keep

        pending = self._ones(self._bsz).to(torch.bool) if active is None else active.clone()
        ok = self._zeros(self._bsz).to(torch.bool)
        _zeta_delta = self._zeros(self._bsz, self._vardim)
        _dveq_qp = self._zeros(self._bsz, (self._T+1) * self._nx)
        _dvneq_qp = self._zeros(self._bsz, self._T * self._ng)

        for qc in self._qp_config:
            eps, maxIter = qc.get('eps'), qc.get('maxIter')
            ids = pending.nonzero(as_tuple=True)[0]
            
            if ids.numel() == 0:
                break
            
            Q, p, G, q, A, b, Gs, qs, As, bs = (v[ids] for v in (_Qv, _pv, _Gv, _qv, _Av, _bv, _Gs, _qs, _As, _bs))
            scale = qc.get('scale', self._qp_objective_scale)
            if scale == 1.0:
                zeta_delta, dveq_qp, dvneq_qp = solve_qp(Q, p, Gs, qs, As, bs, eps, maxIter)
            else:
                zeta_delta, dveq_qp, dvneq_qp = solve_qp(
                    Q / scale, p / scale, Gs, qs, As, bs, eps / scale, maxIter
                )
                # Undo objective scaling before the original residual tests.
                dveq_qp, dvneq_qp = dveq_qp * scale, dvneq_qp * scale
            zeta_delta, dveq_qp, dvneq_qp = [cast(Tensor, v) for v in [zeta_delta, dveq_qp, dvneq_qp]]
            dveq_qp = dveq_qp / scale_a[ids]
            dvneq_qp = dvneq_qp / scale_g[ids]

            slack_qp = q - bmv(G, zeta_delta) # (bq, gd)
            stat = bmv(Q, zeta_delta) + p + bmv(A.permute(0, 2, 1), dveq_qp) + bmv(G.permute(0, 2, 1), dvneq_qp) # (bq, vdim)
            res = torch.stack([
                (bmv(A, zeta_delta) - b).norm(float('inf'), dim=-1),
                (-slack_qp).clamp_min(0.0).norm(float('inf'), dim=-1),
                stat.norm(float('inf'), dim=-1),
                (dvneq_qp * slack_qp).norm(float('inf'), dim=-1),
            ], dim=-1) # (bq, 4)
            res_dv = (-dvneq_qp).clamp_min(0.0).norm(float('inf'), dim=-1) # (bq, )
            valid = (res < 1e-4).all(dim=-1) & (res_dv < 1e-3)
            # output
            _zeta_delta[ids] = torch.where(valid.unsqueeze(-1), zeta_delta, 0.0)
            _dveq_qp[ids] = torch.where(valid.unsqueeze(-1), dveq_qp, 0.0)
            _dvneq_qp[ids] = torch.where(valid.unsqueeze(-1), dvneq_qp, 0.0)
            ok[ids] = valid
            pending[ids] = ~valid
        return _zeta_delta, _dveq_qp, _dvneq_qp, ok

    def _check_primal_feasibility(self) -> Tensor:
        r_eq = (-self._bv[:self._bsz]).norm(float('inf'), dim=-1) # (b, )
        r_neq = (-self._qv[:self._bsz]).clamp_min(0.0).norm(float('inf'), dim=-1) # (b, )
        pf_ok = (r_eq < 1e-3) & \
                (r_neq < 1e-3)
        return pf_ok  # (b, )

    def _check_nlp_kkt(self, dveqv: Tensor, dvneqv: Tensor, zeta_delta: Optional[Tensor]=None) -> Tuple[Tensor, Tensor]:
        stat = (self._pv[:self._bsz] + bmv(self._Av[:self._bsz].permute(0, 2, 1), dveqv) + bmv(self._Gv[:self._bsz].permute(0, 2, 1), dvneqv)).norm(float('inf'), dim=-1) # (b, )
        r_dv = (-dvneqv).clamp_min(0.0).norm(float('inf'), dim=-1) # (b, )
        r_cp = (dvneqv * self._qv[:self._bsz]).norm(float('inf'), dim=-1) # (b, )
        stat_ok = stat < 1e-3
        kkt_ok  = stat_ok & (r_dv < 1e-3) & (r_cp < 1e-3)
        return kkt_ok, stat_ok

    def _line_search(self, zeta_delta: Tensor, dveq: Tensor, dvneq: Tensor, pred: Tensor, x0: Tensor, params: SystemParams, active: Tensor) -> Tuple[Tensor, Tensor]:
        if self._correction != 'off':
            return corrected_search(self, zeta_delta, dveq, dvneq, pred, x0, params, active)
        _alphas: Tensor = self._ls_alpha_init * self._ones(self._bsz)
        accepts: Tensor = torch.zeros(self._bsz, dtype=torch.bool, device=self._device)
        if not active.any():
            return accepts, _alphas
        _metric_curr = self._metricfunc(self._zeta, dveq, dvneq, x0, params) # (b, )
        
        for j in range(self._ls_max_num):
            pending = active & ~accepts
            if not pending.any():
                break

            _zeta_tmp = self._zeta[:self._bsz] + _alphas.unsqueeze(-1).unsqueeze(-1) * zeta_delta
            _metric_tmp = self._metricfunc(_zeta_tmp, dveq, dvneq, x0, params, mode='temp') # (b, )
            
            ok = pending & (_metric_tmp <= _metric_curr + 1e-4 * _alphas * pred + 1e-8) # (b, )
            accepts = accepts | ok
            _alphas = torch.where(pending & ~ok, _alphas * self._ls_decay_rate, _alphas)
        return accepts, _alphas

    def _metricfunc(self, zeta: Tensor, dveq: Tensor, dvneq: Tensor, x0: Tensor, params: SystemParams, mode: str='main') -> Tensor:
        '''
        Arguments:
            - zeta[b, T+1, nv]
            - dveq[b, T+1, nx]
            - dvneq[b, T, ng]
        '''
        if mode == 'main':
            _bv, _qv = self._bv, self._qv
        elif mode == 'temp':
            pm1, _, _ = self._prepare_terms(zeta, params, orders=(0, ))
            self._update_zero_order_term(zeta, x0, pm1['dynamic'], pm1['barrier'], mode='temp')
            _bv, _qv = self._btmpv, self._qtmpv
        
        metric = self._zeros(self._bsz)
        ctpm: Tuple[Dict, Dict] = params.get('cost')
        rho1, rho2 = self._slack_weight
        weq, wneq = self._metric_weight

        # cost
        slack1 = zeta[:self._bsz, :self._Tm, self._ntau: self._ntau+self._nb] # (b, Tm, nb)
        slack2 = zeta[:self._bsz, 0, self._ntau+self._nb:] # (b, nb)
        metric += self._cost.get_cost(zeta[:self._bsz, :, :self._ntau], self._tcon(ctpm, 'full')).squeeze(-1).sum(1) # (b, )
        metric += rho1 * slack1.sum(dim=(1, 2)) + rho2/2 * slack1.square().sum(dim=(1, 2)) # (b, )
        metric += rho1 * slack2.sum(dim=1) + rho2/2 * slack2.square().sum(dim=1) # (b, )

        # equation & inequation
        metric += (1.1 * dveq.norm(float('inf'), dim=-1)).clamp_min(weq) * (-_bv[:self._bsz]).norm(1, dim=-1)
        metric += (1.1 * dvneq.norm(float('inf'), dim=-1)).clamp_min(wneq) * (-_qv[:self._bsz]).clamp_min(0.0).norm(1, dim=-1)
        return metric
    
    def _metricfunc_direct(self, zeta_delta: Tensor, dveq: Tensor, dvneq: Tensor) -> Tensor:
        weq, wneq = self._metric_weight
        _weq = (1.1 * dveq.norm(float('inf'), dim=-1)).clamp_min(weq) # (b, )
        _wneq = (1.1 * dvneq.norm(float('inf'), dim=-1)).clamp_min(wneq) # (b, )

        sign_eq = ((-self._bv[:self._bsz] >= 0).to(self._dtype) - 0.5)
        viol = (-self._qv[:self._bsz] > 0).to(self._dtype)
        # _pv: (b, vd) * zd: (b, vd), _bv: (b, xd) @ D: (b, xd)
        metric_dir: Tensor = (self._pv[:self._bsz] * zeta_delta).sum(-1) + \
        _weq * 2 * (sign_eq * bmv(self._Av[:self._bsz], zeta_delta)).sum(-1) + \
        _wneq * (viol * bmv(self._Gv[:self._bsz], zeta_delta)).sum(-1)
        return metric_dir # (b, )
        
    def _reconstruct(self, x0: Tensor, params: SystemParams):
        dypm: Tuple[Dict, Dict] = params.get('dynamic')
        _zeta = self._zeta.clone()
        self._zeta[:self._bsz, 0, :self._nx] = x0
        self._zeta[:self._bsz, :self._T-1, self._nx: self._ntau] = self._zeta[:self._bsz, 1:self._T, self._nx: self._ntau].clamp(self._umin, self._umax)
        # rollout
        for t in range(self._T):
            self._zeta[:self._bsz, t+1, :self._nx] = self._dynamic.forward(self._zeta[:self._bsz, t, :self._ntau].unsqueeze(1), self._tcon(dypm, t)).squeeze(1)
        
        if not self._first_forward:
            self._dveq.zero_()
            self._dvneq.zero_()

    def _reconstruct_slack(self, params: SystemParams):
        dypm: Tuple[Dict, Dict] = params.get('barrier')
        # barrier
        br = self._barrier.forward(self._zeta[:self._bsz, :, :self._nx], self._tcon(dypm, 'full')) # (b, T+1, nb)
        brm = bmv(self._brwt, br.permute(0, 2, 1)).permute(0, 2, 1) # (b, Tm, nb)
        brv = br[:, 1, :] - (1 - self._gamma[:, 0, :, 0]) * br[:, 0, :] # (b, nb)
        self._zeta[:self._bsz, :self._Tm, self._ntau: self._ntau+self._nb] = (-brm).clamp_min(0.0) + 1e-3
        self._zeta[:self._bsz, 0, self._ntau+self._nb:] = (-brv).clamp_min(0.0) + 1e-3

    def _prepare_terms(self, _zeta: Tensor, params: SystemParams, orders: Tuple) -> Tuple[Optional[Dict], Optional[Dict], Optional[Dict]]:
        ctpm: Tuple[Dict, Dict] = params.get('cost')
        dypm: Tuple[Dict, Dict] = params.get('dynamic')
        brpm: Tuple[Dict, Dict] = params.get('barrier')
        _prepares: List = list()

        for ord in range(3):
            if ord not in orders:
                _prepares.append(None)
                continue
            _ppe: Dict = dict()

            if ord > 0:
                _ppe['cost'] = self._cost.get_cost(_zeta[:self._bsz, :, :self._ntau], self._tcon(ctpm, 'full'), order=ord).squeeze(2)
            if ord == 2:
                _ppe['dynamic'] = None
                _ppe['barrier'] = None
                _prepares.append(_ppe)
                continue

            _ppe['dynamic']  = self._dynamic.forward(_zeta[:self._bsz, self._tdx, :self._ntau], self._tcon(dypm), order=ord)
            _ppe['barrier']  = self._barrier.forward(_zeta[:self._bsz, :, :self._nx], self._tcon(brpm, 'full'), order=ord)
            _prepares.append(_ppe)
        return tuple(_prepares)

    def _update_zero_order_term(self, _zeta: Tensor, x0: Tensor, dy: Tensor, br: Tensor, mode: str='main'):
        '''
        Arguments:
            - _zeta[b, T+1, nze]
            - x0[b, nx]
            - dy[b, T, nx]
            - br[b, T+1, nb]
            - mode: option - ['main', 'temp']
        '''
        if mode not in ['main', 'temp']: raise ValueError('Mode must be main/temp.')
        _b = self._b if mode == 'main' else self._btmp
        _q = self._q if mode == 'main' else self._qtmp

        u = _zeta[:self._bsz, :self._T, self._nx: self._ntau] # (b, T, nu)
        _slack1 = _zeta[:self._bsz, :self._Tm, self._ntau: self._ntau+self._nb] # (b, Tm, nb)
        _slack2 = _zeta[:self._bsz, 0, self._ntau+self._nb:] # (b, nb)

        # equation
        _b[:self._bsz, 0] = _zeta[:self._bsz, 0, :self._nx] - x0 # (b, nx)
        _b[:self._bsz, 1:] = _zeta[:self._bsz, 1:, :self._nx] - dy
        
        # inequation
        # brwt: (b, nb, Tm, T+1) @ br: (b, nb, T+1)
        brm = bmv(self._brwt, br.permute(0, 2, 1)).permute(0, 2, 1) # (b, Tm, nb)
        _q[:self._bsz, :self._Tm, :self._nb] = brm + _slack1
        # add (m-1)-th constraint
        _q[:self._bsz, 0, self._nb: 2*self._nb] = br[:, 1, :] - (1 - self._gamma[:, 0, :, 0]) * br[:, 0, :] + _slack2 # (b, nb)
        
        _q[:self._bsz, :, 2*self._nb: self._nd] = torch.concat([
            u - self._umin, # (b, T, nu)
            self._umax - u, # (b, T, nu)
        ], dim=-1) # (b, T, 2*nu)
        _q[:self._bsz, :self._Tm, self._nd: self._nd+self._nb] = _slack1 # (b, Tm, nb)
        _q[:self._bsz, 0, self._nd+self._nb:] = _slack2 # (b, nb)

        if self._first_update[mode][0]:
            _q[:self._bsz, self._Tm:, :self._nb] = 1
            _q[:self._bsz, 1:, self._nb: 2*self._nb] = 1
            _q[:self._bsz, self._Tm:, self._nd: self._nd+self._nb] = 1
            _q[:self._bsz, 1:, self._nd+self._nb:] = 1
            self._first_update[mode][0] = False

    def _update_one_order_term(self, _zeta: Tensor, ct: Tensor, dy: Tensor, br: Tensor, mode: str='main'):
        '''
        Arguments:
            - _zeta[b, T+1, nze]
            - ct[b, T+1, ntau]: 1-order cost
            - dy[b, T, nx, ntau]: 1-order dynamic
            - br[b, T+1, nb, nx]: 1-order barrier
            - mode: option - ['main', 'temp']
        '''
        if mode not in ['main', 'temp']: raise ValueError('Mode must be main/temp.')
        rho1, rho2 = self._slack_weight
        _p = self._p if mode == 'main' else self._ptmp
        _A = self._A if mode == 'main' else self._Atmp
        _G = self._G if mode == 'main' else self._Gtmp
        
        _p[:self._bsz, :, :self._ntau] = ct # (b, T+1, ntau)
        _p[:self._bsz, :self._Tm, self._ntau: self._ntau+self._nb] = rho1 + rho2 * _zeta[:self._bsz, :self._Tm, self._ntau: self._ntau+self._nb] # (b, Tm, nb)
        _p[:self._bsz, 0, self._ntau+self._nb:] = rho1 + rho2 * _zeta[:self._bsz, 0, self._ntau+self._nb:] # (b, nb)

        # equation jacobian
        _A[:self._bsz, self._tdx+1, :, self._tdx, :self._ntau] = dy.permute(1, 0, 2, 3) # (T, b, nx, ntau)
        _A[:self._bsz, self._tf, :, self._tf, :self._ntau] = -self._cx.T # (T+1, b, nx, ntau)
        
        # inequation jacobian
        # brwt: (b, nb, 1, Tm, T+1) @ brm: (b, nb, ntau, T+1, T+1) -> (b, nb, ntau, Tm, T+1)
        # _G: (b, Tm, nb, T+1, ntau)
        brv = (br @ self._cx.T) # (b, T+1, nb, ntau)
        brm = brv.permute(0, 2, 3, 1).diag_embed() # (b, nb, ntau, T+1, T+1)
        _G[:self._bsz, :self._Tm, :self._nb, :, :self._ntau] = -(self._brwt.unsqueeze(2) @ brm).permute(0, 3, 1, 4, 2)
        _G[:self._bsz, 0, self._nb: 2*self._nb, 0, :self._ntau] = (1 - self._gamma[:, 0, :, 0].unsqueeze(-1)) * brv[:, 0] # (b, nb, ntau)
        _G[:self._bsz, 0, self._nb: 2*self._nb, 1, :self._ntau] = -brv[:, 1] # (b, nb, ntau)
        _G[:self._bsz, self._tdx, 2*self._nb: self._nd, self._tdx, :self._ntau] = torch.concat([-self._cu.T, self._cu.T], dim=0) # (b, T, nu, ntau)

        if self._first_update[mode][1]:
            # csI: (T+1, nb, T+1, nb)
            _G[:self._bsz, :self._Tm, :self._nb, :, self._ntau: self._ntau+self._nb] = -self._csI[:self._Tm] # (b, Tm, nb, T+1, nb)
            _G[:self._bsz, 0, self._nb: 2*self._nb, 0, self._ntau+self._nb:] = -self._csI[0, :, 0, :] # (b, nb, nb)

            # for slack
            _G[:self._bsz, :self._Tm, self._nd: self._nd+self._nb, :, self._ntau: self._ntau+self._nb] = -self._csI[:self._Tm] # (b, Tm, nb, T+1, nb)
            _G[:self._bsz, 0, self._nd+self._nb:, 0, self._ntau+self._nb:] = -self._csI[0, :, 0, :] # (b, 2, nb, nb)
            self._first_update[mode][1] = False

    def _update_two_order_term(self, _zeta: Tensor, ct: Tensor, dy: Tensor, br: Tensor, dveq: Tensor, dvneq: Tensor, mode: str='main'):
        '''
        Arguments:
            - _zeta[b, T+1, nze]
            - ct[b, T+1, ntau, ntau]: 2-order cost
            - dy[b, T, nx, ntau, ntau]: 2-order dynamic
            - br[b, T+1, nb, nx, nx]: 2-order barrier
            - dveq[b, T+1, nx]
            - dvneq[b, T, ng]
            - mode: option - ['main', 'temp']
        '''
        if mode not in ['main', 'temp']: raise ValueError('Mode must be main/temp.')
        rho2 = self._slack_weight[1]
        _Q = self._Q if mode == 'main' else self._Qtmp
        
        _Q[:self._bsz, self._tf, :self._ntau, self._tf, :self._ntau] = ct.permute(1, 0, 2, 3) # (T+1, b, ntau, ntau)

        if self._two_order_mode == 'heading':
            curv = self._dynamic.heading_curv(_zeta[:self._bsz, :self._T, :self._ntau], dveq[:self._bsz, 1:]) # (b, T, ntau, ntau)
            _Q[:self._bsz, self._tdx, :self._ntau, self._tdx, :self._ntau] += curv.permute(1, 0, 2, 3)


        _Q[:self._bsz, self._T, self._nx: self._ntau, self._T, :] = 0.0 # (b, nu, nv)
        _Q[:self._bsz, self._T, :, self._T, self._nx: self._ntau] = 0.0 # (b, nv, nu)
        # cuI: (nu, nu)
        _Q[:self._bsz, self._T, self._nx: self._ntau, self._T, self._nx: self._ntau] = 1e-3 * self._cuI # (b, nu, nu)

        # only once
        if self._first_update[mode][2]:
            # csI: (T+1, nb, T+1, nb)
            _Q[:self._bsz, :self._Tm, self._ntau: self._ntau+self._nb, :self._Tm, self._ntau: self._ntau+self._nb] = rho2 * self._csI[:self._Tm, :, :self._Tm, :] # (b, Tm, nb, Tm, nb)
            _Q[:self._bsz, 0, self._ntau+self._nb:, 0, self._ntau+self._nb:] = rho2 * self._csI[0, :, 0, :] # (b, nb, nb)
            self._first_update[mode][2] = False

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
        self._zetav = self._zeta.view(self._mbsz, _vdim)
        self._Qv = self._Q.view(self._mbsz, _vdim, _vdim)
        self._pv = self._p.view(self._mbsz, _vdim)
        self._Av = self._A.view(self._mbsz, _xdim, _vdim)
        self._bv = self._b.view(self._mbsz, _xdim)
        self._Gv = self._G.view(self._mbsz, _gdim, _vdim)
        self._qv = self._q.view(self._mbsz, _gdim)
        self._dveqv = self._dveq.view(self._mbsz, _xdim)
        self._dvneqv = self._dvneq.view(self._mbsz, _gdim)
        # tmp
        self._Qtmpv = self._Qtmp.view(self._mbsz, _vdim, _vdim)
        self._ptmpv = self._ptmp.view(self._mbsz, _vdim)
        self._Atmpv = self._Atmp.view(self._mbsz, _xdim, _vdim)
        self._btmpv = self._btmp.view(self._mbsz, _xdim)
        self._Gtmpv = self._Gtmp.view(self._mbsz, _gdim, _vdim)
        self._qtmpv = self._qtmp.view(self._mbsz, _gdim)

        # getitem
        # self._zetav = self._zetav[:, :self._vardim]
        # self._Qv = self._Qv[:, :self._vardim, :self._vardim]
        # self._pv = self._pv[:, :self._vardim]
        # self._Av = self._Av[..., :self._vardim]
        # self._Gv = self._Gv[..., :self._vardim]
        # # tmp
        # self._Qtmpv = self._Qtmpv[:, :self._vardim, :self._vardim]
        # self._ptmpv = self._ptmpv[:, :self._vardim]
        # self._Atmpv = self._Atmpv[..., :self._vardim]
        # self._Gtmpv = self._Gtmpv[..., :self._vardim]

    def _process_qp_result(self, *vs: Tensor) -> List[Tensor]:
        return [v.flatten() for v in vs]

    def _tcon(self, pitem: Tuple[Dict, Dict], t: Optional[Union[int, str]]=None) -> Tuple[Dict, Dict]:
        '''
        Arguments:
            - pitem
            - t: options: 'curr', 'next', 'full', 'taobao', any int and None
        '''
        ps, psdims = pitem
        if t is None or t == 'curr':
            _t = self._tdx
        elif t == 'next':
            _t = self._tdx + 1
        elif t == 'full':
            _t = self._tf
        elif t == 'taobao':
            _t = self._tb
        elif isinstance(t, int):
            _t = t * self._t
        else:
            raise ValueError('param of t not in option list.')
        
        return {**ps, 't': _t}, {**psdims, 't': None}

    def tcon(self, params: Tuple[Dict, Dict], t: Optional[Union[int, str]]=None) -> Tuple[Dict, Dict]:
        return self._tcon(params, t)

    def _buffer_matrix(self, umin: Tensor, umax: Tensor):
        _vdim = (self._T+1) * self._nv
        self._zeta: Tensor
        self._zeta_cache: Tensor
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
        self._tb: Tensor
        self._tf: Tensor
        self._t: Tensor

        # register
        self.register_buffer('_zeta', self._zeros(self._mbsz, self._T+1, self._nv), persistent=False)
        self.register_buffer('_zeta_cache', self._zeros(self._mbsz, self._T+1, self._nv), persistent=False)
        self.register_buffer('_dveq', self._zeros(self._mbsz, self._T+1, self._nx), persistent=False)
        self.register_buffer('_dvneq', self._zeros(self._mbsz, self._T, self._ng), persistent=False)
        self.register_buffer('_umin', umin, persistent=False)
        self.register_buffer('_umax', umax, persistent=False)
        
        self.register_buffer('_Q', self._zeros(self._mbsz, self._T+1, self._nv, self._T+1, self._nv), persistent=False)
        self.register_buffer('_p', self._zeros(self._mbsz, self._T+1, self._nv), persistent=False)
        self.register_buffer('_A', self._zeros(self._mbsz, self._T+1, self._nx, self._T+1, self._nv), persistent=False)
        self.register_buffer('_b', self._zeros(self._mbsz, self._T+1, self._nx), persistent=False)
        self.register_buffer('_G', self._zeros(self._mbsz, self._T, self._ng, self._T+1, self._nv), persistent=False)
        self.register_buffer('_q', self._zeros(self._mbsz, self._T, self._ng), persistent=False)

        self.register_buffer('_cx', self._eye(self._ntau, self._nx), persistent=False)
        self.register_buffer(
            '_cu',
            torch.concat([self._zeros(self._nx, self._nu), self._eye(self._nu)], dim=0),
            persistent=False,
        ) # (ntau, nu)
        self.register_buffer('_csO', self._ones(self._T, self._nb), persistent=False)
        self.register_buffer('_csI', self._eye((self._T+1) * self._nb).view(self._T+1, self._nb, self._T+1, self._nb), persistent=False)
        self.register_buffer('_cuI', self._eye(self._nu), persistent=False)
        self.register_buffer('_cQI', self._eye(_vdim), persistent=False)
        self.register_buffer('_tdx', self._arange(0, self._T), persistent=False)
        self.register_buffer('_tb', self._arange(0, self._T+1-self._m), persistent=False)
        self.register_buffer('_tf', self._arange(0, self._T+1), persistent=False)
        self.register_buffer('_t', torch.ones(1, device=self._device, dtype=torch.int), persistent=False)

        # tmp matrix
        self._Qtmp: Tensor
        self._ptmp: Tensor
        self._Atmp: Tensor
        self._btmp: Tensor
        self._Gtmp: Tensor
        self._qtmp: Tensor
        
        self.register_buffer('_Qtmp', self._zeros(self._mbsz, self._T+1, self._nv, self._T+1, self._nv), persistent=False)
        self.register_buffer('_ptmp', self._zeros(self._mbsz, self._T+1, self._nv), persistent=False)
        self.register_buffer('_Atmp', self._zeros(self._mbsz, self._T+1, self._nx, self._T+1, self._nv), persistent=False)
        self.register_buffer('_btmp', self._zeros(self._mbsz, self._T+1, self._nx), persistent=False)
        self.register_buffer('_Gtmp', self._zeros(self._mbsz, self._T, self._ng, self._T+1, self._nv), persistent=False)
        self.register_buffer('_qtmp', self._zeros(self._mbsz, self._T, self._ng), persistent=False)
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