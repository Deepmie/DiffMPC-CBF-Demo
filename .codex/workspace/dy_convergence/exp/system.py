from diffmpc_cbf_cp import Cost, Dynamic, Barrier, SystemParams
from diffmpc_cbf_cp.utils import bmv
from metadrive.constants import PGDrivableAreaProperty
from typing import List, Dict, Tuple, Union, Optional, Any
import torch
from torch import Tensor
import torch.nn as nn
from .net import *
import math

'''
state: [px, py, psi, v] (4)
control: [a, delta] (2)
'''


class MetaDriveCost(Cost):
    def __init__(
            self,
            nx: int,
            nu: int,
            nb: int,
            T: int,
            vref: float,
            device: torch.device,
            dtype: torch.dtype,
        ):
        super().__init__(nx, nu, nb, T, device, dtype)
        self._vref = vref
        self._ctx_net = ContextNetwork(6, 6).to(self._device, self._dtype)
        self._buffer_matrix()

    # NOTE:
    # should design RELU(V(xt+1) - V(xt))
    def _define_cost_function(self, tau: Tensor, params: Dict[str, Any]) -> Tensor:
        '''
        Arguments:
            - tau[T+1, ntau]: combination of x and u
            - params: some parameters of stage cost function
        Returns:
            - Cost[T+1, 1]: the cost sequence of T+1 element
        '''
        px, py, psi, v, vy, r, dltpr, a, dlt = [tau[:, i:i+1] for i in range(self._ntau)]
        t: Tensor       = params.get('t')
        hid: Tensor     = params.get('hid') # (T+1, 4)
        prefs: Tensor   = params.get('pref') # (T+1, 2)
        psirefs: Tensor = params.get('psiref') # (T+1, 1)
        vref: Tensor    = params.get('vref') # (T+1, 1)

        # caculate error
        c, s = torch.cos(psirefs), torch.sin(psirefs) # (T+1, 1)
        p_delta = torch.concat([px, py], dim=-1) - prefs # (T+1, 2)
        es = c * p_delta[:, 0: 1] + s * p_delta[:, 1: 2]
        en = -s * p_delta[:, 0: 1] + c * p_delta[:, 1: 2]
        epsi = torch.atan2(torch.sin(psi - psirefs), torch.cos(psi - psirefs))

        x = torch.concat([
            es.square(),
            en.square(),
            epsi.square(),
            (v - vref).square(),
            a.square(),
            dlt.square(),
        ], dim=-1) # (T+1, 6)
        return 0.5 * (self.w * hid * x).sum(dim=-1, keepdim=True)

    def _get_hidden(self, x: Tensor, params: Dict) -> Tensor:
        '''
        Arguments:
            -x[b, T+1, nx]
            -prefs[b, T+1, 2]
            -psirefs[b, T+1, 1]
            -t[T+1,]
        '''
        bsz = x.shape[0]
        px, py, psi, v, vy, r, dltpr = [x[..., i:i+1] for i in range(x.shape[-1])] # (b, T+1, 1)
        t: Tensor = params.get('t')
        vref: Tensor = params.get('vref') # (b, T+1, 1)
        prefs: Tensor = params.get('pref') # (b, T+1, 2)
        psirefs: Tensor = params.get('psiref') # (b, T+1, 1)
        
        # caculate error
        c, s = torch.cos(psirefs), torch.sin(psirefs) # (b, T+1, 1)
        p_delta = torch.concat([px, py], dim=-1) - prefs # (b, T+1, 2)
        es = c * p_delta[..., 0: 1] + s * p_delta[..., 1: 2]
        en = -s * p_delta[..., 0: 1] + c * p_delta[..., 1: 2]
        epsi = torch.atan2(torch.sin(psi - psirefs), torch.cos(psi - psirefs))

        ctx: Tensor = self._norm_ctx(es, en, epsi, v, vref, t, bsz)
        hid: Tensor = self._ctx_net(ctx) # (b, T+1, 6)
        return hid

    def _norm_ctx(self, es: Tensor, en: Tensor, epsi: Tensor, v: Tensor, vref: Tensor, t: Tensor, bsz: int) -> Tensor:
        t_norm = (t / self._T).view(1, -1, 1).expand(bsz, t.shape[0], 1) # (b, T+1, 1)
        return torch.concat([
            es / 5.0,  # (b, T+1, 1)
            en / 1.75,  # (b, T+1, 1)
            epsi / 0.30,  # (b, T+1, 1)
            (v - vref) / 5.0,  # (b, T+1, 1)
            v / 10.0,  # (b, T+1, 1)
            t_norm,  # (b, T+1, 1)
        ], dim=-1)  # (b, T+1, 6)

    def _buffer_matrix(self):
        self.w: Tensor

        _w: Tensor = torch.ones(self._T+1, 6, device=self._device, dtype=self._dtype)
        _w[self._T, :4] = 10.00 # es, en, epsi, ev
        _w[self._T, 4:] = 0.00  # a, delta
        self.register_buffer('w', _w.clone(), persistent=False)


class MetaDriveDynamic(Dynamic):
    def __init__(
            self,
            nx: int,
            nu: int,
            T: int,
            L_wb: float,
            lr: float,
            delta_t: float,
            yaw_gain: float,
            eps: float,
            device: torch.device,
            dtype: torch.dtype,
            smooth_control_abs: bool = False,
        ):
        super().__init__(nx, nu, T, device, dtype)
        self.smooth_control_abs = smooth_control_abs
        self._L_wb = L_wb
        self._lr = lr
        self._k = self._lr / self._L_wb
        self._delta_t = delta_t
        self._yaw_gain = yaw_gain
        self._eps = eps
        self.dymnet = DymNet(ipt_dim=16, out_dim=6).to(device, dtype)
    
    def _define_dynamic_equation(self, tau: Tensor, params: Dict[str, Any]) -> Tensor:
        '''
        Arguments:
            - tau[T, ntau]: combination of x and u
            - params: some parameters of dynamic equation
        Returns:
            - Next State[T, nx]: the next state sequence of T+1 element
        '''
        px, py, psi, v, vy, r, dltpr, a, dlt = [tau[:, i:i+1] for i in range(self._ntau)] # (T, 1)
        # xnext_res: Union[Tensor, float, None] = params.get('hid') # (, 6) or 0
        # if xnext_res is None: xnext_res = 0.0
        vx = (v**2 - vy**2).clamp_min(1e-3).sqrt() # (T, 1)
        xnext_res = self._get_hidden(tau, params)
        xnext_base: Tensor = torch.concat([
            vx * self._delta_t,
            vy * self._delta_t,
            r * self._delta_t,
            v + a * self._delta_t,
            vy,
            r,
        ], dim=-1) # (T, 6)
        xnext = xnext_base + xnext_res # (T, 6)
        dx, dy, dpsi, vnext, vynext, rnext = [xnext[:, i:i+1] for i in range(xnext.shape[1])]
        c, s = psi.cos(), psi.sin() # (T, 1)
        return torch.concat([
            px + c*dx - s*dy,
            py + s*dx + c*dy,
            psi + dpsi,
            vnext,
            vynext,
            rnext,
            dlt,
        ], dim=-1) # (T, 7)

    def _get_hidden(self, tau: Tensor, params: Dict[str, Any]):
        '''
        Arguments:
            - tau[b, ntau]: combination of x and u
            - params: some parameters of dynamic equation
        '''
        px, py, psi, v, vy, r, dltpr, a, dlt = [tau[:, i:i+1] for i in range(self._ntau)] # (b, 1)
        ctx: Tensor = torch.concat([
            v, vy, r, dltpr, a, dlt,
            vy * r,
            vy.square(),
            r * v,
            dlt * v,
            a * dlt,
            # Smooth the feature kink near zero without changing DymNet weights.
            (a.square() + 0.01**2).sqrt() if self.smooth_control_abs else a.abs(),
            (dlt.square() + 0.003**2).sqrt() if self.smooth_control_abs else dlt.abs(),
            v.square(),
            dlt - 0.1 * vy,
            dltpr - dlt,
        ], dim=-1) # (b, 16)
        return self.dymnet(ctx) # (b, 6)

    def heading_curv(self, tau: Tensor, dveq: Tensor) -> Tensor:
        '''
        Arguments:
            - tau[b, T, ntau]: combination of x and u
            - dveq[b, T, nx]: dual variable of equation
        Returns:
            - weight[b, T, ntau, ntau]
        '''
        bsz = tau.shape[0]
        psi, v, dlt = tau[..., 2:3], tau[..., 3:4], tau[..., 8:9]
        dlt_tan = torch.tan(dlt) # (b, T, 1)
        angle = psi + torch.atan(self._k * dlt_tan) # (b, T, 1)
        beta = self._k * (1.0 + dlt_tan.square()) / (1.0 + (self._k * dlt_tan).square()) # (b, T, 1)
        pj = dveq[..., 0:1] * torch.cos(angle) + dveq[..., 1:2] * torch.sin(angle) # (b, T, 1)
        wt = (-self._delta_t * v * pj).clamp_min(0) # (b, T, 1)
        drt = torch.zeros(size=[bsz, self._T, self._ntau], dtype=self._dtype, device=self._device) # (b, T, ntau)
        drt[..., 2:3] = 1.0
        drt[..., 5:6] = beta
        return wt.unsqueeze(-1) * drt.unsqueeze(-1) * drt.unsqueeze(-2)


class MetaDriveDynamicBicycleModel(Dynamic):
    def __init__(
            self,
            nx: int,
            nu: int,
            T: int,
            L_wb: float,
            lr: float,
            delta_t: float,
            yaw_gain: float,
            eps: float,
            device: torch.device,
            dtype: torch.dtype,
        ):
        super().__init__(nx, nu, T, device, dtype)
        self._L_wb = L_wb
        self._lr = lr
        self._k = self._lr / self._L_wb
        self._delta_t = delta_t
        self._yaw_gain = yaw_gain
        self._eps = eps
    
    def _define_dynamic_equation(self, tau: Tensor, params: Dict[str, Any]) -> Tensor:
        '''
        Arguments:
            - tau[T, ntau]: combination of x and u
            - params: some parameters of dynamic equation
        Returns:
            - Next State[T, nx]: the next state sequence of T+1 element
        '''
        px, py, psi, v, vy, r, dltpr, a, dlt = [tau[:, i:i+1] for i in range(self._ntau)] # (T, 1)
        beta = torch.arctan(self._k * torch.tan(dlt))
        yaw  = self._yaw_gain * v * torch.sin(beta) / self._lr
        return torch.concat([
            px + self._delta_t * v * torch.cos(psi + beta),
            py + self._delta_t * v * torch.sin(psi + beta),
            psi + self._delta_t * yaw,
            v + self._delta_t * a,
            v * torch.sin(beta),
            yaw,
            dlt,
        ], dim=-1) # (T, 6)

    def _get_hidden(self, tau: Tensor, *args, **kwargs):
        return 
        
    def heading_curv(self, tau: Tensor, dveq: Tensor) -> Tensor:
        '''
        Arguments:
            - tau[b, T, ntau]: combination of x and u
            - dveq[b, T, nx]: dual variable of equation
        Returns:
            - weight[b, T, ntau, ntau]
        '''
        bsz = tau.shape[0]
        psi, v, dlt = tau[..., 2:3], tau[..., 3:4], tau[..., 8:9]
        dlt_tan = torch.tan(dlt) # (b, T, 1)
        angle = psi + torch.atan(self._k * dlt_tan) # (b, T, 1)
        beta = self._k * (1.0 + dlt_tan.square()) / (1.0 + (self._k * dlt_tan).square()) # (b, T, 1)
        pj = dveq[..., 0:1] * torch.cos(angle) + dveq[..., 1:2] * torch.sin(angle) # (b, T, 1)
        wt = (-self._delta_t * v * pj).clamp_min(0) # (b, T, 1)
        drt = torch.zeros(size=[bsz, self._T, self._ntau], dtype=self._dtype, device=self._device) # (b, T, ntau)
        drt[..., 2:3] = 1.0
        drt[..., 5:6] = beta
        return wt.unsqueeze(-1) * drt.unsqueeze(-1) * drt.unsqueeze(-2)


class MetaDriveBarrier(Barrier):
    def __init__(
            self,
            nx: int,
            nu: int,
            nb: int,
            T: int,
            m: int,
            L: float,
            W: float,
            eps: float,
            delta_t: float,
            road_margin: float,
            device: torch.device,
            dtype: torch.dtype,
        ):
        '''
        Extra Arguments:
            - L: long axis
            - W: short axis
            - ymin: min value of y
            - ymax: max value of y
        '''
        super().__init__(nx, nu, nb, T, m, device, dtype)
        self._L = L
        self._W = W
        self._eps = eps
        self._delta_t = delta_t
        self._road_margin = road_margin
        # self.dlt_net = DeltaNetwork(4).to(device, dtype)
        self.vhgm_net  = GammaNetwork(11, self._m).to(device, dtype)
        self.rdgm_net  = GammaNetwork(7, self._m).to(device, dtype)
        self._nh = self._nb - 2

    def _define_barrier_function(self, x: Tensor, params: Dict[str, Any]) -> Tensor:
        '''
        Arguments:
            - x[T, nx]: current state
            - params:
              other vehicle position, (T+1, nh, 2)
              pref: (T+1, 2)
              psiref: (T+1, 1)
        Returns:
            - Next State[T, nb]: the next state sequence of T+1 element
        '''
        p, psi, v = x[:, 0:2], x[:, 2:3], x[:, 3:4]
        t: Tensor      = params.get('t')
        hid: Tensor    = params.get('hid')
        pvc: Tensor    = params.get('pvc')[t]    # (T+1, nh, 2)
        psivc: Tensor  = params.get('psivc')[t]  # (T+1, nh, 1)
        lenvc: Tensor  = params.get('lenvc')  # (nh, )
        widvc: Tensor  = params.get('widvc')  # (nh, )
        maskvc: Tensor = params.get('maskvc') # (nh, ) or None
        pref: Tensor   = params.get('pref')[t]   # (T+1, 2)
        psiref: Tensor = params.get('psiref')[t] # (T+1, 1)
        nleft: Tensor  = params.get('nleft')[t]  # (T+1, 1)
        nright: Tensor = params.get('nright')[t] # (T+1, 1)
        # _hid = 0.0 if hid is None else hid[t]

        # vehicle cbf
        psi_cos, psi_sin = torch.cos(psi), torch.sin(psi) # (T+1, 1)
        R = torch.concat([
            torch.concat([ psi_cos, psi_sin], dim=-1).unsqueeze(1), # (T+1, 1, 2)
            torch.concat([-psi_sin, psi_cos], dim=-1).unsqueeze(1), # (T+1, 1, 2)
        ], dim=1).unsqueeze(1) # (T+1, 1, 2, 2)
        # p
        p_delta = pvc - p.unsqueeze(1) # (T+1, nh, 2)
        p_delta_r = bmv(R, p_delta) # (T+1, nh, 2)
        x_delta, y_delta = p_delta_r[..., 0], p_delta_r[..., 1] # (T+1, nh)
        # psi
        psi_delta = psivc - psi.unsqueeze(1) # (T+1, nh, 1)
        c_rel = torch.sqrt(psi_delta.cos().square() + self._eps).squeeze(-1) # (T+1, nh)
        s_rel = torch.sqrt(psi_delta.sin().square() + self._eps).squeeze(-1) # (T+1, nh)
        
        a_rect = self._L / 2 + c_rel * (lenvc / 2) + s_rel * (widvc / 2) # (T+1, nh)
        b_rect = self._W / 2 + s_rel * (lenvc / 2) + c_rel * (widvc / 2) # (T+1, nh)
        circ = math.sqrt(2)
        a = circ * a_rect
        b = circ * b_rect
        hvc = (x_delta / a).square() + (y_delta / b).square() - 1 # (T+1, nh)
        if maskvc is not None: hvc = maskvc * hvc + (1 - maskvc)

        # road cbf
        c, s = torch.cos(psiref), torch.sin(psiref) # (T+1, 1)
        pref_delta = p - pref # (T+1, 2)
        psiref_delta = psi - psiref # (T+1, 1)
        en = -s * pref_delta[:, 0: 1] + c * pref_delta[:, 1: 2] # (T+1, 1)
        epsi = torch.atan2(torch.sin(psiref_delta), torch.cos(psiref_delta)) # (T+1, 1)
        body = 0.5 * self._L * torch.sqrt(epsi.sin().square() + self._eps) + 0.5 * self._W * torch.sqrt(epsi.cos().square() + self._eps) # (T+1, 1)
        edge = body + self._road_margin
        return torch.concat([
            hvc, # (T+1, nh)
            nleft - edge - en, # (T+1, 1)
            nright - edge + en, # (T+1, 1)
        ], dim=-1) # (T+1, nh+2)

    def _get_hidden(self, x: Tensor, params: Dict) -> Tensor:
        return None
    #     '''
    #     Arguments:
    #         - x[b, T+1, nx]: init state
    #         - params: some parameters of dynamic equation
    #     '''
    #     p, psi, v = x[..., 0:2], x[..., 2:3], x[..., 3:4] # (b, T+1, *)
    #     t: Tensor      = params.get('t')   # (T+1, )
    #     pvc: Tensor    = params.get('pvc') # (b, T+1, nh, 2)
    #     t_batch = t.unsqueeze(0).unsqueeze(-1).expand(self._bsz, -1, self._nh).unsqueeze(-1) # (b, T+1, nh, 1)

    #     # vehicle cbf
    #     p_delta = pvc[:, t] - p.unsqueeze(2) # (b, T+1, nh, 2)
    #     ctx = torch.concat([
    #         p_delta, # (b, T+1, nh, 2)
    #         p_delta.norm(p=2, dim=-1, keepdim=True), # (b, T+1, nh, 1)
    #         t_batch, # (b, T+1, nh, 1)
    #     ], dim=-1) # (b, T+1, nh, 4)
    #     hid: Tensor = self.dlt_net(ctx).squeeze(-1) # (b, T+1, nh)
    #     return hid

    def _get_gamma(self, x: Tensor, params: Dict) -> Tensor:
        '''
        Arguments:
            - x[b, T+1, nx]
            - params: some parameters of dynamic equation
        Returns:
            - hid[b, T+1, nb, m]
        '''
        x = x.detach()
        bsz = x.shape[0]
        p, psi, v = x[..., 0:2], x[..., 2:3], x[..., 3:4]
        t: Tensor      = params.get('t')      # (b, T+1, )
        pvc: Tensor    = params.get('pvc')[:, t]    # (b, T+1, nh, 2)
        psivc: Tensor  = params.get('psivc')[:, t]  # (b, T+1, nh, 1)
        lenvc: Tensor  = params.get('lenvc')  # (b, nh, )
        widvc: Tensor  = params.get('widvc')  # (b, nh, )
        maskvc: Tensor = params.get('maskvc') # (b, nh, ) or None
        pref: Tensor   = params.get('pref')[:, t]   # (b, T+1, 2)
        psiref: Tensor = params.get('psiref')[:, t] # (b, T+1, 1)
        nleft: Tensor  = params.get('nleft')[:, t]  # (b, T+1, 1)
        nright: Tensor = params.get('nright')[:, t] # (b, T+1, 1)
        t_norm = t / self._T

        # vehicle ctx
        psi_cos, psi_sin = torch.cos(psi), torch.sin(psi) # (b, T+1, 1)
        R = torch.stack([
            torch.concat([ psi_cos, psi_sin], dim=-1),
            torch.concat([-psi_sin, psi_cos], dim=-1),
        ], dim=-2).unsqueeze(2) # (b, T+1, 1, 2, 2)
        p_delta = pvc - p.unsqueeze(2) # (b, T+1, nh, 2)
        p_delta_r = bmv(R, p_delta) # (b, T+1, nh, 2)

        x_delta, y_delta = p_delta_r[..., 0:1], p_delta_r[..., 1:2]
        # get closing
        p_delta_r_dist   = p_delta_r.norm(p=2, dim=-1, keepdim=True) # (b, T+1, nh, 1)
        closing = torch.zeros_like(p_delta_r_dist) # (b, T+1, nh, 1)
        closing[:, 1:] = (p_delta_r_dist[:, 1:] - p_delta_r_dist[:, :-1]) / self._delta_t # (b, T, nh, 1)
        closing[:, 0] = closing[:, 1]

        psi_delta = psivc - psi.unsqueeze(2) # (b, T+1, nh, 1)
        psi_delta = torch.atan2(torch.sin(psi_delta), torch.cos(psi_delta))
        c_rel = torch.sqrt(psi_delta.cos().square() + self._eps) # (b, T+1, nh, 1)
        s_rel = torch.sqrt(psi_delta.sin().square() + self._eps) # (b, T+1, nh, 1)
        a_rect = self._L / 2 + c_rel * (lenvc.view(bsz, 1, self._nh, 1) / 2) + s_rel * (widvc.view(bsz, 1, self._nh, 1) / 2) # (b, T+1, nh, 1)
        b_rect = self._W / 2 + s_rel * (lenvc.view(bsz, 1, self._nh, 1) / 2) + c_rel * (widvc.view(bsz, 1, self._nh, 1) / 2) # (b, T+1, nh, 1)
        circ = math.sqrt(2)
        a = circ * a_rect
        b = circ * b_rect
        hvc = (x_delta / a).square() + (y_delta / b).square() - 1.0 # (b, T+1, nh, 1)

        # get relate vel
        v_oth = torch.zeros_like(pvc) # (b, T+1, nh, 2)
        v_oth[:, :-1] = (pvc[:, 1:] - pvc[:, :-1]) / self._delta_t
        v_oth[:, -1] = v_oth[:, -2]
        v_ego = torch.concat([
            v * torch.cos(psi),
            v * torch.sin(psi),
        ], dim=-1) # (b, T, 2)
        v_rel = v_oth - v_ego.unsqueeze(2) # (b, T+1, nh, 2)
        v_rel_r = bmv(R, v_rel) # (b, T+1, nh, 2)
        vx_rel, vy_rel = v_rel_r[..., 0:1], v_rel_r[..., 1:2] # (b, T+1, nh, 2)
        mask = maskvc.view(bsz, 1, self._nh, 1) # (b, 1, nh, 1)
        far = 1.0 - mask

        x_delta        = mask * x_delta
        y_delta        = mask * y_delta
        p_delta_r_dist = mask * p_delta_r_dist + far * 50.0
        closing        = mask * closing
        psi_delta      = mask * psi_delta
        vx_rel         = mask * vx_rel
        vy_rel         = mask * vy_rel
        hvc            = mask * hvc + far * 1.0
        
        ctx_vh = torch.concat([
            x_delta / 20.0, # (b, T+1, nh, 1)
            y_delta / 10.0, # (b, T+1, nh, 1)
            p_delta_r_dist / 20.0, # (b, T+1, nh, 1)
            closing / 2.0,  # (b, T+1, nh, 1)
            psi_delta / 0.5, # (b, T+1, nh, 1)
            vx_rel / 5.0,
            vy_rel / 5.0,
            hvc / 5.0,
            v.unsqueeze(2).expand(-1, -1, self._nh, 1) / 10.0,
            mask.expand(-1, t.shape[0], -1, -1),
            t_norm.view(1, -1, 1, 1).expand(bsz, t.shape[0], self._nh, 1),
        ], dim=-1) # (b, T+1, nh, 11)
        
        # road ctx
        c, s = torch.cos(psiref), torch.sin(psiref) # (b, T+1, 1)
        pref_delta = p - pref # (b, T+1, 2)
        psiref_delta = psi - psiref # (b, T+1, 1)
        en = -s * pref_delta[..., 0:1] + c * pref_delta[..., 1:2] # (b, T+1, 1)
        epsi = torch.atan2(torch.sin(psiref_delta), torch.cos(psiref_delta)) # (b, T+1, 1)
        margin_left = nleft - en
        margin_right = nright + en
        v_lat = v * torch.sin(epsi) # (b, T+1, 1)
        apch_left = v_lat
        apch_right = -v_lat
        side_left = torch.ones_like(en)
        side_right = -torch.ones_like(en)
        t_road = t_norm.view(1, -1, 1).expand(bsz, t.shape[0], 1) # (b, T+1, 1)
        
        ctx_rd = torch.stack([
            # left road
            torch.concat([
                margin_left / 5.0,
                epsi / 0.3,
                v / 10.0,
                apch_left / 2.0,
                nleft / 5.0,
                side_left,
                t_road,
            ], dim=-1),
            # right road
            torch.concat([
                margin_right / 5.0,
                epsi / 0.3,
                v / 10.0,
                apch_right / 2.0,
                nright / 5.0,
                side_right,
                t_road,
            ], dim=-1),
        ], dim=2) # (b, T+1, 2, 7)

        hid = torch.concat([
            self.vhgm_net(ctx_vh), # (b, T+1, nh, m)
            self.rdgm_net(ctx_rd), # (b, T+1, 2, m)
        ], dim=2) # (b, T+1, nb, m)
        return hid