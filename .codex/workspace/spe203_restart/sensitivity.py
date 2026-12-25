from straight import params, model, save, SQPStatus
from check import read
import torch, numpy as np


@torch.no_grad()
def main():
    m = model('199')
    m.reset()
    seq = read('warm')
    for k, d in enumerate(seq[:57]):
        z, st = m.forward(m._tensor(d['x'])[None], params(m, d))
        np.testing.assert_allclose(z.cpu().numpy().reshape(16, 16), d['z'], rtol=0, atol=1e-8)
    d = seq[57]
    init = m._zeta.clone()
    measures = []
    for dyaw in [0, 1e-8, -1e-8, 1e-6, -1e-6, 1e-4, -1e-4, 1e-3, -1e-3, .01, -.01]:
        m.reset()
        m._zeta.copy_(init)
        state = m._tensor(d['x'])[None]
        state[0, 2] += dyaw
        par = params(m, d)
        z, st = m.forward(state, par)
        z = z.reshape(16, 16)
        if dyaw == 0: np.testing.assert_allclose(z.cpu().numpy(), d['z'], rtol=0, atol=1e-8)
        h = m._barrier.forward(z[None, :, :4], m.tcon(par['barrier'], 'full'))[0]
        psi1 = h[1] - (1 - m._gamma[0, 0, :, 0]) * h[0]
        row = dict(yaw_offset=dyaw,
                   acc=float(z[0, 4]),
                   steer=float(z[0, 5]),
                   psi1_veh0=float(psi1[0]),
                   psi1_veh1=float(psi1[1]),
                   psi1_veh2=float(psi1[2]),
                   status=SQPStatus(int(st)).name)
        measures.append(row)
        print(row)
    save('sensitivity', measures)


if __name__ == '__main__': main()
