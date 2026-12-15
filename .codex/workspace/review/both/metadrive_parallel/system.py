from diffmpc_cbf_cp import Cost, Dynamic, Barrier, SystemParams
from diffmpc_cbf_cp.utils import bmv
from typing import List, Dict, Tuple, Union, Optional, Any
import torch
from torch import Tensor
import torch.nn as nn
from .net import *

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
            batch_size: int,
            vref: float,
            device: torch.device,
            dtype: torch.dtype,
        ):
        super().__init__(nx, nu, nb, T, device, dtype)
        self._vref = vref
        self._bsz = batch_size
        self._ctx_net = ContextNetwork(4, 4).to(self._device, self._dtype)
        self._buffer_matrix()
    
    def _define_cost_function(self, tau: Tensor, params: Dict[str, Any]) -> Tensor:
        '''
        Arguments:
            - tau[T+1, ntau]: combination of x and u
            - params: some parameters of stage cost function
        Returns:
            - Cost[T+1, 1]: the cost sequence of T+1 element
        '''
        px, py, psi, v, a, delta = [tau[:, i:i+1] for i in range(self._ntau)]
        t: Tensor       = params.get('t')
        hid: Tensor     = params.get('hid') # (T+1, 4)
        prefs: Tensor   = params.get('pref') # (b, T+1, 2)
        psirefs: Tensor = params.get('psiref') # (b, T+1, 1)
        vref: Tensor    = params.get('vref') # float

        # caculate error
        c, s = torch.cos(psirefs), torch.sin(psirefs) # (b, T+1, 1)
        p_delta = torch.concat([px, py], dim=-1) - prefs # (b, T+1, 2)
        es = c * p_delta[..., 0: 1] + s * p_delta[..., 1: 2]
        en = -s * p_delta[..., 0: 1] + c * p_delta[..., 1: 2]
        epsi = torch.atan2(torch.sin(psi - psirefs), torch.cos(psi - psirefs))

        x = torch.concat([
            es.square(),
            en.square(),
            epsi.square(),
            a.square() + delta.square(),
        ], dim=-1) # (T+1, 4)
        return 0.5 * (self.w * hid * x).sum(dim=-1, keepdim=True) + 0.5 * hid[:, 0: 1] * (v - vref).square()

    def get_cost(self, tau: Tensor, params: Tuple[Dict, Dict], order: int = 0):
        # With perception frozen, each stage is quadratic in the local road frame.
        if order not in (1, 2):
            return super().get_cost(tau, params, order)
        ps = params[0]
        hid = ps['hid']
        ws, wn, wp, wu = (self.w * hid).unbind(-1)
        angle = ps['psiref'].squeeze(-1)
        c, s = angle.cos(), angle.sin()
        xx = ws * c.square() + wn * s.square()
        yy = ws * s.square() + wn * c.square()
        xy = (ws - wn) * c * s
        wv = hid[..., 0]
        if order == 2:
            H = torch.diag_embed(torch.stack((xx, yy, wp, wv, wu, wu), -1))
            H[..., 0, 1] = xy
            H[..., 1, 0] = xy
            return H.unsqueeze(2)
        dx, dy = (tau[..., :2] - ps['pref']).unbind(-1)
        yaw = tau[..., 2] - angle
        grad = torch.stack((xx * dx + xy * dy, xy * dx + yy * dy,
                            wp * torch.atan2(yaw.sin(), yaw.cos()),
                            wv * (tau[..., 3] - ps['vref']),
                            wu * tau[..., 4], wu * tau[..., 5]), -1)
        return grad.unsqueeze(2)

    def _get_hidden(self, x: Tensor, params: Dict) -> Tensor:
        '''
        Arguments:
            -x[b, T+1, nx]
            -prefs[b, T+1, 2]
            -psirefs[b, T+1, 1]
            -t[T+1,]
        '''
        px, py, psi, v = [x[..., i:i+1] for i in range(x.shape[-1])] # (b, T+1, 1)
        t: Tensor = params.get('t')
        vref: Tensor = params.get('vref') # float
        prefs: Tensor = params.get('pref') # (b, T+1, 2)
        psirefs: Tensor = params.get('psiref') # (b, T+1, 1)
        
        # caculate error
        c, s = torch.cos(psirefs), torch.sin(psirefs) # (b, T+1, 1)
        p_delta = torch.concat([px, py], dim=-1) - prefs # (b, T+1, 2)
        es = c * p_delta[..., 0: 1] + s * p_delta[..., 1: 2]
        en = -s * p_delta[..., 0: 1] + c * p_delta[..., 1: 2]
        epsi = torch.atan2(torch.sin(psi - psirefs), torch.cos(psi - psirefs))

        ctx: Tensor = torch.concat([
            es, # (b, T+1, 1)
            en, # (b, T+1, 1)
            epsi, # (b, T+1, 1)
            t.unsqueeze(0).expand(self._bsz, -1).unsqueeze(-1), # (b, T+1, 1)
        ], dim=-1).detach() # (b, T+1, 4)
        hid: Tensor = self._ctx_net(ctx) # (b, T+1, 4)
        return hid

    def _buffer_matrix(self):
        self.w: Tensor
        self.hid_prev: Tensor

        _w: Tensor = torch.ones(self._T+1, 4, device=self._device, dtype=self._dtype)
        _w[self._T, :3] = 10.00
        _w[self._T, 3:] = 0.00
        self.register_buffer('w', _w.clone())
        self.register_buffer('hid_prev', torch.zeros(self._bsz, self._T+1, 4, requires_grad=False))


class MetaDriveDynamic(Dynamic):
    def __init__(
            self,
            nx: int,
            nu: int,
            T: int,
            L: float,
            delta_t: float,
            eps: float,
            device: torch.device,
            dtype: torch.dtype,
        ):
        super().__init__(nx, nu, T, device, dtype)
        self._L = L
        self._delta_t = delta_t
        self._eps = eps
        self.res_net = ResidualNetwork(nx).to(device, dtype)
    
    def _define_dynamic_equation(self, tau: Tensor, params: Dict[str, Any]) -> Tensor:
        '''
        Arguments:
            - tau[T, ntau]: combination of x and u
            - params: some parameters of dynamic equation
        Returns:
            - Next State[T, nx]: the next state sequence of T+1 element
        '''
        px, py, psi, v, a, delta = [tau[:, i:i+1] for i in range(self._ntau)]
        hid: Tensor = params.get('hid', 0.0) # (T+1, 4)

        beta = torch.arctan(0.5 * torch.tan(delta)) # (T, 1)
        return torch.concat([
            px + self._delta_t * v * torch.cos(psi + beta),
            py + self._delta_t * v * torch.sin(psi + beta),
            psi + self._delta_t * v * torch.sin(beta) / (self._L / 2),
            v + self._delta_t * a,
        ], dim=-1) + hid # (T, nx)

    def heading_curvature(self, tau: Tensor, dual: Tensor) -> Tensor:
        """PSD part of the position multiplier curvature in psi + beta."""
        psi, v, delta = tau[..., 2], tau[..., 3], tau[..., 5]
        tangent = delta.tan()
        angle = psi + (0.5 * tangent).atan()
        beta_prime = 0.5 * (1 + tangent.square()) / (1 + 0.25 * tangent.square())
        projected = dual[..., 0] * angle.cos() + dual[..., 1] * angle.sin()
        weight = (-self._delta_t * v * projected).clamp_min(0)
        direction = torch.zeros_like(tau)
        direction[..., 2] = 1
        direction[..., 5] = beta_prime
        return weight[..., None, None] * direction.unsqueeze(-1) * direction.unsqueeze(-2)

    def _get_hidden(self, x: Tensor, params: Dict) -> Tensor:
        '''
        Arguments:
            - x[b, T, nx]: init state
            - params: some parameters of dynamic equation
        '''
        # NOTE: tau -> x, drop `u`
        res: Tensor = self.res_net(x) # (b, T, nx)
        return res
        

class MetaDriveBarrier(Barrier):
    def __init__(
            self,
            nx: int,
            nu: int,
            nb: int,
            T: int,
            m: int,
            batch_size: int,
            L: float,
            W: float,
            eps: float,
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
        super().__init__(nx, nu, nb, T, m, batch_size, device, dtype)
        self._L = L
        self._W = W
        self._eps = eps
        # self.dlt_net = DeltaNetwork(4).to(device, dtype)
        self.vhgm_net  = GammaNetwork(7, self._m).to(device, dtype)
        self.rdgm_net  = GammaNetwork(5, self._m).to(device, dtype)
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
        pvc: Tensor    = params.get('pvc')    # (T+1, nh, 2)
        psivc: Tensor  = params.get('psivc')  # (T+1, nh, 1)
        lenvc: Tensor  = params.get('lenvc')  # (nh, )
        widvc: Tensor  = params.get('widvc')  # (nh, )
        maskvc: Tensor = params.get('maskvc') # (nh, ) or None
        pref: Tensor   = params.get('pref')   # (T+1, 2)
        psiref: Tensor = params.get('psiref') # (T+1, 1)
        nleft: Tensor  = params.get('nleft')  # (T+1, 1)
        nright: Tensor = params.get('nright') # (T+1, 1)
        _hid = 0.0 if hid is None else hid[t]

        # vehicle cbf
        psi_cos, psi_sin = torch.cos(psi), torch.sin(psi) # (T+1, 1)
        R = torch.concat([
            torch.concat([ psi_cos, psi_sin], dim=-1).unsqueeze(1), # (T+1, 1, 2)
            torch.concat([-psi_sin, psi_cos], dim=-1).unsqueeze(1), # (T+1, 1, 2)
        ], dim=1).unsqueeze(1) # (T+1, 1, 2, 2)
        # p
        p_delta = pvc[t] - p.unsqueeze(1) # (T+1, nh, 2)
        p_delta_r = bmv(R, p_delta) # (T+1, nh, 2)
        x_delta, y_delta = p_delta_r[..., 0], p_delta_r[..., 1] # (T+1, nh)
        # psi
        psi_delta = psivc[t] - psi.unsqueeze(1) # (T+1, nh, 1)
        c_rel = torch.sqrt(psi_delta.cos().square() + self._eps).squeeze(-1) # (T+1, nh)
        s_rel = torch.sqrt(psi_delta.sin().square() + self._eps).squeeze(-1) # (T+1, nh)
        
        a = self._L / 2 + c_rel * (lenvc / 2) + s_rel * (widvc / 2) + _hid # (T+1, nh)
        b = self._W / 2 + s_rel * (lenvc / 2) + c_rel * (widvc / 2) + _hid # (T+1, nh)
        hvc = (x_delta / a).square() + (y_delta / b).square() - 1 # (T+1, nh)
        if maskvc is not None: hvc = maskvc * hvc + (1 - maskvc)

        # road cbf
        c, s = torch.cos(psiref[t]), torch.sin(psiref[t]) # (T+1, 1)
        pref_delta = p - pref[t] # (T+1, 2)
        psiref_delta = psi - psiref[t] # (T+1, 1)
        en = -s * pref_delta[:, 0: 1] + c * pref_delta[:, 1: 2] # (T+1, 1)
        epsi = torch.atan2(torch.sin(psiref_delta), torch.cos(psiref_delta)) # (T+1, 1)
        body = 0.5 * self._L * torch.sqrt(epsi.sin().square() + self._eps) + 0.5 * self._W * torch.sqrt(epsi.cos().square() + self._eps) # (T+1, 1)
        return torch.concat([
            hvc, # (T+1, nh)
            nleft[t] - body - en, # (T+1, 1)
            nright[t] - body + en, # (T+1, 1)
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
        p, psi, v = x[..., 0:2], x[..., 2:3], x[..., 3:4]
        t: Tensor      = params.get('t')      # (T+1, )
        pvc: Tensor    = params.get('pvc')[:, t]    # (b, T+1, nh, 2)
        psivc: Tensor  = params.get('psivc')[:, t]  # (b, T+1, nh, 1)
        pref: Tensor   = params.get('pref')[:, t]   # (b, T+1, 2)
        psiref: Tensor = params.get('psiref')[:, t] # (b, T+1, 1)
        nleft: Tensor  = params.get('nleft')[:, t] # (b, T+1, 1)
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
        closing[:, 1:] = p_delta_r_dist[:, 1:] - p_delta_r_dist[:, :-1] # (b, T, nh, 1)
        closing[:, 0] = closing[:, 1]

        psi_delta = psivc - psi.unsqueeze(2) # (b, T+1, nh, 1)
        psi_delta = torch.atan2(torch.sin(psi_delta), torch.cos(psi_delta))
        ctx_vh = torch.concat([
            x_delta, # (b, T+1, nh, 1)
            y_delta, # (b, T+1, nh, 1)
            p_delta_r_dist, # (b, T+1, nh, 1)
            closing,  # (b, T+1, nh, 1)
            psi_delta, # (b, T+1, nh, 1)
            v.unsqueeze(2).expand(-1, -1, self._nh, 1),
            t_norm.view(1, -1, 1, 1).expand(self._bsz, t.shape[0], self._nh, 1),
        ], dim=-1) # (b, T+1, nh, 7)
        
        # road ctx
        c, s = torch.cos(psiref), torch.sin(psiref) # (b, T+1, 1)
        pref_delta = p - pref # (b, T+1, 2)
        psiref_delta = psi - psiref
        en = -s * pref_delta[..., 0:1] + c * pref_delta[..., 1:2] # (b, T+1, 1)
        epsi = torch.atan2(torch.sin(psiref_delta), torch.cos(psiref_delta))
        t_road = t_norm.view(1, -1, 1).expand(self._bsz, t.shape[0], 1) # (b, T+1, 1)
        ctx_rd = torch.stack([
            torch.concat([en, epsi, v, nleft, t_road], dim=-1),
            torch.concat([en, epsi, v, nright, t_road], dim=-1),
        ], dim=2) # (b, T+1, 2, 5)

        hid = torch.concat([
            self.vhgm_net(ctx_vh), # (b, T+1, nh, m)
            self.rdgm_net(ctx_rd), # (b, T+1, 2, m)
        ], dim=2) # (b, T+1, nb, m)
        return hid