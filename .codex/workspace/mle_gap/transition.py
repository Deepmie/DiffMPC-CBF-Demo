"""Differentiable forward-motion prototype. No changes to the live MPC."""
import numpy as np
import torch
from torch import nn
from torch.nn.functional import silu

class Transition(nn.Module):
    """State [x, y, psi, speed, body_vy, yaw_rate, last_delta], control [a, delta].
    SI units, radians, 0.1 s. Use .to(input) for dtype/device matching.
    """
    def __init__(self, path):
        super().__init__()
        names = 'mu sd ym ys w0 w1 w2 b0 b1 b2'.split()
        with np.load(path) as arrays:
            for i, name in enumerate(names):
                self.register_buffer(name, torch.tensor(arrays[f'a{i}'].squeeze(), dtype=torch.float64))

    def forward(self, state, control):
        x, y, psi, v, b, w, p = state.unbind(-1)
        a, d = control.unbind(-1)
        f = torch.stack((v,b,w,p,a,d,b*w,b*b,w*v,d*v,a*d,a.abs(),d.abs(),v*v,d-.1*b,p-d), -1)
        z = silu((f-self.mu)/self.sd @ self.w0 + self.b0)
        correction = (silu(z @ self.w1 + self.b1) @ self.w2 + self.b2)*self.ys + self.ym
        vx = (v*v-b*b).clamp_min(1.e-12).sqrt()
        base = torch.stack((.1*vx,.1*b,.1*w,v+.1*a,b,w), -1)
        dx, dy, da, vn, bn, wn = (base+correction).unbind(-1)
        c, s = psi.cos(), psi.sin()
        return torch.stack((x+c*dx-s*dy,y+s*dx+c*dy,psi+da,vn,bn,wn,d), -1)

if __name__ == '__main__':
    from common import load, extended
    data = load('base')
    expected = np.load('rich.npz')['mlp']
    worst = 0.
    for seed in range(201,211):
        model = Transition(f'data/fold{seed}.npz')
        valid = (data['seed']==seed) & data['valid']
        x = data['x'][valid]
        state = torch.tensor(np.c_[x[:,:3],extended(x)], requires_grad=True)
        controls = torch.tensor(data['z'][valid,:15,4:6], requires_grad=True)
        traj = []
        current = state
        for u in controls.unbind(1):
            current = model(current,u)
            traj.append(current[:,:4])
        pred = torch.stack(traj,1)
        worst = max(worst, np.abs(pred.detach().numpy()-expected[valid]).max())
        for grad in torch.autograd.grad(pred.sum(), (state,controls)):
            assert grad.isfinite().all()
    print('Max deviation from numpy',worst)
    assert worst<1e-4
