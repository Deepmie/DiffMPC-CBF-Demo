from pathlib import Path
import sys, json, random, os
import numpy as np
import torch
from math import pi
from drive.system import MetaDriveCost, MetaDriveBarrier, MetaDriveDynamic
from drive.env import ParallelEnv, get_config
from diffmpc_cbf_cp import DmcfAdo, SystemParams, SQPStatus


def model(epoch, *, baseline=False):
    dev = torch.device("cuda", 0)
    dt = torch.float64
    cost = MetaDriveCost(4, 2, 5, 15, 10., dev, dt)
    dyn = MetaDriveDynamic(4, 2, 15, 2.46894, 1.4166, .1, .55, .001, dev, dt)
    dyn.beta_gain = float(os.getenv('BETA_GAIN','1'))
    dyn._yaw_gain *= float(os.getenv('YAW_SCALE','1'))
    print('pos, yaw',dyn.beta_gain,dyn._yaw_gain)
    if baseline:
        from drive.unscaled import MetaDriveBarrier as B
    else:
        B = MetaDriveBarrier
    bar = B(4, 2, 5, 15, 2, 4.515, 1.852, .001, .1, dev, dt)
    if os.getenv("ROAD_MARGIN"):
        bar._road_margin = float(os.getenv("ROAD_MARGIN"))
    lo = torch.tensor([-5., -40 * pi / 180], device=dev, dtype=dt)
    hi = torch.tensor([2.8, 40 * pi / 180], device=dev, dtype=dt)
    m = DmcfAdo(4,
                2,
                5,
                15,
                2,
                1,
                cost,
                dyn,
                bar,
                lo,
                hi,
                two_order_mode='heading',
                device=dev,
                dtype=dt)
    dyn.requires_grad_(False)
    m.train()
    folder = Path('../../../log/ct-br-spe/ckpt')
    if epoch != 'new':
        path = folder / 'epoch_199.pt' if epoch == '199' else Path(epoch)
        ck = torch.load(path, map_location='cpu', weights_only=True)
        m.load_state_dict(ck['state_dict'])
    m._slack_weight = [1e3, 1e3]
    print('slack', m._slack_weight)
    return m


def run(epoch, tag, *, baseline=False):
    os.environ['SPE_TRACE'] = '1'
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    seed = int(os.getenv('SCENE', '203'))
    Env = ParallelEnv
    config = get_config(1, seed, False)
    env = Env(1, config, 2, 15, .1, 10., 3, 2.5)
    try:
        m = model(epoch, baseline=baseline)
        bar = m._barrier
        m.reset()
        env.reset_async([seed])
        env.recv_step(1)
        parts = []
        with open(tag + '.jsonl', 'w', buffering=1) as output, torch.enable_grad():
            for k in range(500):
                env.get_transitor_data_async()
                pref, psi, l, r, v, p, h, length, width, mask = map(m._tensor, env.recv_transitor())
                par = SystemParams({
                    'cost': {
                        'pref': (pref, 0),
                        'psiref': (psi, 0),
                        'vref': (v, 0)
                    },
                    'barrier': {
                        'pvc': (p, 0),
                        'psivc': (h, 0),
                        'lenvc': (length, 0),
                        'widvc': (width, 0),
                        'maskvc': (mask, 0),
                        'gamma': (.2, None),
                        'pref': (pref, 0),
                        'psiref': (psi, 0),
                        'nleft': (l, 0),
                        'nright': (r, 0)
                    }
                })
                env.get_ego_state_async()
                curr = m._tensor(env.recv_egostate())

                z, st = m.forward(curr, par)
                plan = z.reshape(1, 16, m._nv)
                env.ctrl2act_async(z[:, 4:6].detach().clone())
                actions = env.recv_ctrl2act()
                env.step_async(actions)
                ids, _, _, term, trunc, info = env.recv_step()
                x = plan[:, :, :4]
                b = bar.forward(x, m.tcon(par['barrier'], 'full'))
                valid = bool(st[0] == SQPStatus.CONVERGED.value)
                ang = x[:, :, 2] - psi[:, :, 0]
                cw = m._ones(16)
                cw[-1] = 10.
                track = cw * (
                    (x[:, :, :2] - pref).square().sum(2) + torch.atan2(ang.sin(), ang.cos()).square() +
                    (x[:, :, 3] - v[:, :, 0]).square())
                losses = torch.stack(
                    (track.mean(), (torch.relu(.5 - b[:, 1:, :3]).square() * mask.unsqueeze(1)).amax(),
                     torch.relu(.2 - b[:, 1:, 3:]).square().amax()))
                if valid: parts.append(losses)
                d = info[0]
                row = dict(k=k,
                           left=l[0].tolist(),
                           right=r[0].tolist(),
                           length=length[0].tolist(),
                           width=width[0].tolist(),
                           mask=mask[0].tolist(),
                           x=curr[0].tolist(),
                           act=actions[0].tolist(),
                           z=plan[0].tolist(),
                           valid=valid,
                           status=SQPStatus(int(st[0])).name,
                           loss=losses.tolist(),
                           b=b[0].tolist(),
                           g=m._gamma[0].tolist(),
                           cost=par['cost'][0]['hid'][0].tolist(),
                           pref=pref[0].tolist(),
                           psi=psi[0, :, 0].tolist(),
                           vr=v[0, :, 0].tolist(),
                           p=p[0].tolist(),
                           yaw=h[0, :, :, 0].tolist(),
                           ids=[str(i).split('|')[0] for i in env._vids[0]],
                           term=bool(term.item()),
                           trunc=bool(trunc.item()),
                           completion=float(d['route_completion']),
                           **{
                               key: d[key]
                               for key in ('actual', 'before', 'after', 'contacts', 'lane', 'yellow',
                                           'white', 'sidewalk', 'onlane')
                           },
                           **{key: bool(d[key])
                              for key in ('arrive_dest', 'crash', 'out_of_road')})
                print(json.dumps(row), file=output)
                if k % 30 == 0: print(tag, k, d['route_completion'])
                if (term | trunc).item(): break
            if not parts:
                raise RuntimeError('No converged steps')
            mat = torch.stack(parts)

            def risk(a):
                return .3 * a.mean() + .7 * a.topk(max(1, len(a) // 10)).values.mean()

            total = torch.stack((mat[:, 0].mean(), .5 * risk(mat[:, 1]), .5 * risk(mat[:, 2])))
            print('end', k + 1, len(parts), d['route_completion'], d['arrive_dest'], d['crash'],
                  d['out_of_road'], d['contacts'])
            print('loss', total.tolist(), total.sum().item())
            if os.getenv("UPDATE"):
                opt = torch.optim.Adam(list(m._cost.parameters()) + list(bar.parameters()),
                                       lr=float(os.getenv("LR", "0.0001")))
                if epoch not in ('199', 'new'):
                    opt.load_state_dict(
                        torch.load(epoch, map_location="cpu", weights_only=True)["optimizer"])
                total.sum().backward()
                for module in (m._cost, bar.vhgm_net, bar.rdgm_net):
                    g = torch.cat([p.grad.flatten() for p in module.parameters()])
                    print('grad', float(g.norm()), float(g.abs().max()))
                    assert torch.isfinite(g).all()
                opt.step()
                torch.save({'state_dict': m.state_dict(), 'optimizer': opt.state_dict()}, tag + '.pt')
    finally:
        env.close()


if __name__ == '__main__': run(sys.argv[1], sys.argv[2], baseline=bool(os.getenv("SMALL")))
