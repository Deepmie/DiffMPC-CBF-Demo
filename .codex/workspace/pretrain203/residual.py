"""Planar bicycle model and supervised transition residuals, dt=0.1 s."""
from pathlib import Path
import torch
from torch import nn


def wrap(a):
    return torch.atan2(a.sin(), a.cos())


def bicycle(x, u):
    px, py, h, v = x.unbind(-1)
    a, d = u.unbind(-1)
    b = torch.atan((1.4166 / 2.46894) * d.tan())
    return torch.stack([
        px + .1 * v * (h + b).cos(), py + .1 * v *
        (h + b).sin(), h + .055 * v * b.sin() / 1.4166, v + .1 * a
    ], -1)


def history(x, prev):
    diff = x - prev
    h = prev[..., 2]
    lateral = -diff[..., 0] * h.sin() + diff[..., 1] * h.cos()
    return torch.stack([lateral / .1, wrap(diff[..., 2]) / .1, diff[..., 3] / .3], -1)


class Correction(nn.Module):

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.net = nn.Sequential(nn.Linear({
            'state': 4,
            'action': 3,
            'history': 6
        }[kind], 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("scale", torch.tensor([.08, .14, .05, .3], dtype=torch.float64))
        self.double()

    def forward(self, x, u, prev=None):
        px, py, h, v = x.unbind(-1)
        a, d = u.unbind(-1)
        if self.kind == 'state':
            # x,y,heading,speed, with a larger MLP than the original 4-8-4.
            return self.net(torch.stack([px / 100, py / 100, h / 3.14, v / 10], -1)) * self.scale
        inp = torch.stack([v / 10, a / 5, d / .7], -1)
        if self.kind == 'history':
            inp = torch.cat([inp, history(x, prev)], -1)
        f, s, w, dv = (self.net(inp) * self.scale).unbind(-1)
        return torch.stack([h.cos() * f - h.sin() * s, h.sin() * f + h.cos() * s, w, dv], -1)


def load(file):
    m = Correction('history' if Path(file).stem == 'multi' else Path(file).stem)
    m.load_state_dict(torch.load(file, map_location='cpu', weights_only=True))
    return m.eval().requires_grad_(False)


def attach(dyn, file):
    # The derivative wrapper differentiates the correction with respect to the candidate action.
    from diffmpc_cbf_cp.base import DerivativesFunctionWrapper
    dyn.local_model = load(file).to(dyn._device)

    def patched(tau, params):
        x, u = tau[..., :4], tau[..., 4:]
        return dyn._define_dynamic_equation(tau, {}) + dyn.local_model(x, u)

    dyn._dym_equ = DerivativesFunctionWrapper(patched)
