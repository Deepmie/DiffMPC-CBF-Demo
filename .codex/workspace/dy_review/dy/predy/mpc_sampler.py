"""Optional collection-only bicycle MPC. Do not ask an untrained residual to steer."""
import numpy as np
import torch
from diffmpc_cbf_cp import DmcfAdad
from diffmpc_cbf_cp.base import SystemParams, SQPStatus
from ..system import MetaDriveCost, MetaDriveBarrier, MetaDriveDynamic
from ..env.transitor import EnvTransitor
from .collect import LOW, HIGH, DT


class Bicycle(MetaDriveDynamic):
    def _define_dynamic_equation(self, tau, params):
        x, y, psi, speed, _, _, _, a, delta = tau.unbind(-1)
        beta = torch.atan(self._k * delta.tan())
        yaw = self._yaw_gain * speed * beta.sin() / self._lr
        return torch.stack((x + DT*speed*(psi+beta).cos(), y + DT*speed*(psi+beta).sin(),
                            psi + DT*yaw, speed + DT*a, speed*beta.sin(), yaw, delta), -1)

    def heading_curv(self, tau, dveq):
        # The old seven-state implementation writes the steering term into yaw rate.
        psi, v, delta = tau[..., 2], tau[..., 3], tau[..., 8]
        t = delta.tan()
        angle = psi + torch.atan(self._k*t)
        beta_prime = self._k*(1+t.square())/(1+(self._k*t).square())
        dot = dveq[..., 0]*angle.cos() + dveq[..., 1]*angle.sin()
        direction = torch.zeros_like(tau)
        direction[..., 2], direction[..., 8] = 1., beta_prime
        return (-DT*v*dot).clamp_min(0)[..., None, None] * direction[..., :, None] * direction[..., None, :]


class Sampler:
    def __init__(self, device):
        device = torch.empty(0, device=device).device
        dtype = torch.float64
        self.tensor = lambda a: torch.as_tensor(a, device=device, dtype=dtype)
        self.mpc = DmcfAdad(7, 2, 5, 15, 2, 1,
            MetaDriveCost(7, 2, 5, 15, 10., device, dtype),
            Bicycle(7, 2, 15, 2.46894, 1.4166, DT, .55, 1e-3, device, dtype),
            MetaDriveBarrier(7, 2, 5, 15, 2, 4.515, 1.852, .001, DT, .15, device, dtype),
            self.tensor(LOW), self.tensor(HIGH), slack_weight=[1e3, 1e3],
            dynamic_hidden='nouse', device=device, dtype=dtype).eval()

    def reset(self, env):
        self.mpc.reset()
        self.tr = EnvTransitor(env, 15, DT, 10., 3, 2.5)
        self.tr.init_object()

    @torch.no_grad()
    def act(self, x):
        pref, psi, left, right, vref = self.tr._path_planning(
            np.zeros((16, 2)), *[np.zeros((16, 1)) for _ in range(4)])
        traffic = self.tr._predict_traffic_info(
            np.zeros((16, 3, 2)), np.zeros((16, 3, 1)), *[np.zeros(3) for _ in range(3)],
            np.empty(3, dtype='<U80'))
        def fields(**kwargs):
            return {k: (self.tensor(v)[None], 0) for k, v in kwargs.items()}
        pm = SystemParams(dict(cost=fields(pref=pref, psiref=psi, vref=vref),
            barrier=fields(pref=pref, psiref=psi, nleft=left, nright=right,
                           pvc=traffic[0], psivc=traffic[1], lenvc=traffic[2],
                           widvc=traffic[3], maskvc=traffic[4])))
        z, status = self.mpc(self.tensor(x)[None], pm)
        u = z[0, 7:9].cpu().numpy()
        ok = status.item() == SQPStatus.CONVERGED.value and np.isfinite(u).all()
        return (u if ok else None), int(status.item())
