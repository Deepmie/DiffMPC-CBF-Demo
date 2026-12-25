"""One-step residual fitting and held-out open-loop evaluation."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from ..system import MetaDriveDynamic
from .collect import DT


class LearnedDynamic(MetaDriveDynamic):
    """Evaluate the residual at each SQP candidate, including warm-start reconstruction."""
    def _define_dynamic_equation(self, tau, params):
        return super()._define_dynamic_equation(tau, {'hid': self._get_hidden(tau, {})})

    def heading_curv(self, tau, dveq):
        # Cost Hessian only. The old bicycle heading curvature does not apply here.
        return tau.new_zeros((*tau.shape, tau.shape[-1]))


def make_dynamic(device):
    return LearnedDynamic(7, 2, 15, 2.46894, 1.4166, DT, .55, .001,
                          torch.device(device), torch.float64)


def episodes(folder, device):
    groups = {'train': [], 'val': [], 'test': []}
    for path in sorted(Path(folder).glob('*.npz')):
        with np.load(path) as raw:
            seed = int(raw['seed'])
            x, u = raw['states'], raw['controls']
            if not 201 <= seed <= 210 or not np.isclose(raw['dt'], DT):
                raise ValueError(path)
            if x.shape != (len(u)+1,7) or u.shape[1:] != (2,):
                raise ValueError(path)
            if not (np.isfinite(x).all() and np.isfinite(u).all()):
                raise ValueError(path)
            np.testing.assert_allclose(x[1:,6], u[:,1], atol=1.e-7)
            if (raw['terminated'][:-1] | raw['truncated'][:-1] | raw['crash'][:-1]).any():
                raise ValueError(f'Episode spans termination: {path}')
            # Remove just the transition with collision impulse, not the preceding history.
            n = len(u) - int(raw['crash'][-1])
            group = 'train' if seed <= 207 else ('val' if seed == 208 else 'test')
            if n > 0:
                groups[group].append(tuple(torch.tensor(a, device=device, dtype=torch.float64)
                                           for a in (x[:n+1],u[:n])))
    for group, rows in groups.items():
        if not rows:
            raise ValueError(f'Missing {group} episodes')
        u = torch.cat([b for a,b in rows])
        print(group, len(u), 'large', (u[:,1].abs().rad2deg()>20).sum().item(),
              'brake', (u[:,0]<0).sum().item())
        if group == 'train' and u[:,1].std(correction=0) < 1.e-3:
            raise ValueError('Insufficient steering excitation')
    return groups


def examples(rows, feature_model):
    tau = torch.cat([torch.cat((x[:-1],u), -1) for x,u in rows])
    y = torch.cat([x[1:] for x,u in rows])
    # Reuse the exact factory model, including the low-speed clamp and its 16 features.
    z = feature_model._get_hidden(tau, {})
    base = MetaDriveDynamic._define_dynamic_equation(feature_model, tau, {})
    dx, dy, da, dv, db, dr, _ = (y-base).unbind(-1)
    c, s = tau[:,2].cos(), tau[:,2].sin()
    return z, torch.stack((c*dx+s*dy, c*dy-s*dx, torch.atan2(da.sin(),da.cos()),
                            dv,db,dr), -1)


@torch.no_grad()
def export_net(net, stats):
    # Absorb input and output scaling into the original DymNet for strict loading.
    mu, sd, ym, ys = stats
    out = deepcopy(net).eval()
    first, last = out.net[0], out.net[-1]
    first.weight.div_(sd[None])
    first.bias.sub_(first.weight @ mu)
    last.weight.mul_(ys[:,None])
    last.bias.mul_(ys).add_(ym)
    return out


@torch.no_grad()
def evaluate(model, rows):
    results = {}
    for h in [1, 5, 15]:
        windows = [(x,u) for x,u in rows if len(u) >= h]
        if not windows:
            continue
        pred = torch.cat([x[:-h] for x,u in windows])
        truth = torch.cat([x[h:] for x,u in windows])
        for j in range(h):
            commands = torch.cat([u[j:len(u)-h+j+1] for x,u in windows])
            pred = model._define_dynamic_equation(torch.cat((pred, commands), -1), {})
        err = pred - truth
        pos = err[:,:2].norm(dim=-1)
        yaw = torch.atan2(err[:,2].sin(),err[:,2].cos()).abs().rad2deg()
        large = commands[:,1].abs().rad2deg() > 20
        results[h] = dict(n=len(pos), position_m=pos.mean().item(),
                          p95_m=pos.quantile(.95).item(), yaw_deg=yaw.mean().item(),
                          speed_mae=err[:,3].abs().mean().item())
        if h == 1 and large.any():
            results[h]['large_angle_m'] = pos[large].mean().item()
        if not torch.isfinite(err).all():
            raise FloatingPointError(f'Nonfinite rollout, H={h}')
    return results


def train(folder, output, epochs, seed, device):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    data = episodes(folder, device)
    model = make_dynamic(device)
    feature_model = make_dynamic(device)
    feature_model.dymnet = nn.Identity()
    x, y = examples(data['train'], feature_model)
    vx, vy = examples(data['val'], feature_model)
    stats = (x.mean(0), x.std(0, correction=0).clamp_min(1.e-6),
             y.mean(0), y.std(0, correction=0).clamp_min(1.e-6))
    mu, sd, ym, ys = stats
    x, y = (x-mu)/sd, (y-ym)/ys
    val_input, val_label = (vx-mu)/sd, (vy-ym)/ys
    net = model.dymnet
    loss = nn.SmoothL1Loss(beta=.2)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=1.e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0002)
    best = float('inf')
    with open(output/'loss.csv','w') as log:
        print('epoch,train,val',file=log)
        for epoch in range(1, epochs+1):
            total = 0.
            for idx in torch.randperm(len(x), device=device).split(256):
                opt.zero_grad(set_to_none=True)
                error = loss(net(x[idx]), y[idx])
                error.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                total += error.detach()*len(idx)
            sched.step()
            with torch.no_grad():
                score = loss(net(val_input), val_label).item()
                print(epoch, total.item()/len(x), score, sep=',', file=log, flush=True)
                if not np.isfinite(score):
                    raise FloatingPointError('Nonfinite validation loss')
                if score < best:
                    best, best_epoch = score, epoch
                    best_net = export_net(net, stats)
                    torch.testing.assert_close(best_net(vx), net(val_input)*ys+ym,
                                               rtol=1.e-7,atol=1.e-9)
    model.dymnet = best_net
    torch.save(dict(epoch=best_epoch, val_loss=best, dynamic=model.state_dict(), dt=DT,
                    train_seeds=list(range(201,208)), val_seed=208, test_seeds=[209,210]),
               output/'dynamic_best.pt')
    scores = {k:evaluate(model, data[k]) for k in ('val','test')}
    (output/'metrics.json').write_text(json.dumps(scores, indent=2))
    print('best', best_epoch, best, scores)
