"""Fit the history model on short recursive rollouts from seed 203."""
from train import TRAIN, data
from residual import Correction, torch, bicycle, wrap

torch.manual_seed(42)
m = Correction('history')
m.load_state_dict(torch.load('history.pt', map_location='cpu', weights_only=True))
opt = torch.optim.AdamW(m.parameters(), lr=.0004)
H = 15


def windows(path):
    x, u, p, y, _ = data(path)
    n = len(x) - H + 1
    i = torch.arange(n)[:, None] + torch.arange(H)
    return x[:n], p[:n], u[i], y[i]


x, p, u, y = [torch.cat(z) for z in zip(*map(windows, TRAIN))]
print(len(x), 'windows')
for epoch in range(250):
    idx = torch.randint(len(x), (128, ))
    s, prev = x[idx], p[idx]
    total = 0.
    for t in range(H):
        act = u[idx, t]
        prev, s = s, bicycle(s, act) + m(s, act, prev)
        if t + 1 in (1, 5, 15):
            d = s - y[idx, t]
            err = torch.stack([d[:, 0], d[:, 1], wrap(d[:, 2]), d[:, 3]], 1)
            err = err / (torch.tensor([.04, .04, .02, .08]) * (t + 1))
            total += torch.nn.functional.smooth_l1_loss(err, torch.zeros_like(err))
    opt.zero_grad()
    total.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
    opt.step()
    if epoch % 50 == 0: print(epoch, total.item())
torch.save(m.state_dict(), 'multi.pt')
