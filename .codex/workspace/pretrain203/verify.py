import torch
from residual import attach, load, bicycle
from drive.system import MetaDriveDynamic

dyn = MetaDriveDynamic(4, 2, 15, 2.46894, 1.4166, .1, .55, .001, torch.device("cpu"), torch.float64)
path = '../../../log/ct-br-spe/ckpt/epoch_199.pt'
state = torch.load(path, map_location='cpu', weights_only=True)['state_dict']
dyn.load_state_dict({
    k[len('_dynamic.'):]: v
    for k, v in state.items() if k.startswith('_dynamic.')
})
assert not dyn.res_net._net[-1].weight.count_nonzero(
) and not dyn.res_net._net[-1].bias.count_nonzero()
attach(dyn, 'action.pt')
tau = torch.tensor([[[30., 3., .3, 9., 1., .43], [11., 0., -.9, 6., -2., -.1]]],
                   dtype=torch.float64)
x, u = tau[..., :4], tau[..., 4:]
f = lambda z: dyn.forward(z, ({}, {}), order=0)
torch.testing.assert_close(f(tau), bicycle(x, u) + load('action.pt')(x, u))
jac = dyn.forward(tau, ({}, {}), order=1)
fd = torch.stack([(f(tau + e) - f(tau - e)) / 2.e-5 for e in torch.eye(6, dtype=tau.dtype) * 1.e-5],
                 -1)
torch.testing.assert_close(jac, fd, atol=1e-7, rtol=1e-7)
print('max Jacobian error', float((fd - jac).abs().max()))
from augmented import HistoryDynamics

model = HistoryDynamics(4, 2, 15, 2.46894, 1.4166, .1, .55, .001, torch.device("cpu"),
                        torch.float64)
model.correction = load('multi.pt')
prev = x - torch.tensor([.6, .08, .07, .15])
tau = torch.cat([x, prev, u], -1)
f = lambda z: model.forward(z, ({}, {}), order=0)
torch.testing.assert_close(f(tau), torch.cat([bicycle(x, u) + model.correction(x, u, prev), x], -1))
jac = model.forward(tau, ({}, {}), order=1)
fd = torch.stack([(f(tau + e) - f(tau - e)) / 2.e-5
                  for e in torch.eye(10, dtype=tau.dtype) * 1.e-5], -1)
torch.testing.assert_close(jac, fd, atol=1e-7, rtol=1e-7)
print('augmented Jacobian error', float((fd - jac).abs().max()))
for kind in ('action', 'multi'):
    net = load(kind + '.pt')
    x = torch.zeros(4, dtype=torch.float64)
    u = torch.zeros(2, dtype=torch.float64)
    print('at rest', kind, net(x, u, x).tolist())
    print('input Jacobian at rest',
          torch.func.jacrev(lambda a: bicycle(x, a) + net(x, a, x))(u).tolist())
