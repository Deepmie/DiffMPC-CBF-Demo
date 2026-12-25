from pathlib import Path
import sys, json, random, os
import numpy as np
import torch
from math import pi
from drive.system import MetaDriveCost, MetaDriveBarrier, MetaDriveDynamic
from drive.env import ParallelEnv, get_config
from diffmpc_cbf_cp import DmcfAdo, SystemParams, SQPStatus


def model(epoch):
    dev = torch.device("cuda", 0)
    dt = torch.float64
    extended = os.getenv('AUGMENT') == 'multi.pt'
    if extended:
        from augmented import HistoryCost, HistoryDynamics, HistoryBarrier
    cost = (HistoryCost if extended else MetaDriveCost)(4, 2, 5, 15, 10., dev, dt)
    dyn = (HistoryDynamics if extended else MetaDriveDynamic)(4, 2, 15, 2.46894, 1.4166, .1, .55,
                                                              .001, dev, dt)
    bar = (HistoryBarrier if extended else MetaDriveBarrier)(4, 2, 5, 15, 2, 4.515, 1.852, .001, .1,
                                                             .15, dev, dt)
    lo = torch.tensor([-5., -40 * pi / 180], device=dev, dtype=dt)
    hi = torch.tensor([2.8, 40 * pi / 180], device=dev, dtype=dt)
    m = DmcfAdo(8 if extended else 4,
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
    assert m._slack_weight == [1e3, 1e3]
    if extended:
        from residual import load
        dyn.correction = load('multi.pt').to(dev)
        dyn.factor = float(os.getenv('FACTOR', '1'))
    elif os.getenv('AUGMENT'):
        from residual import attach
        attach(m._dynamic, os.environ['AUGMENT'])
    return m.eval().requires_grad_(False)


def run(epoch, tag):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    seed = int(os.getenv('SCENE', '203'))
    Env = ParallelEnv
    config = get_config(1, seed, False)
    env = Env(1, config, 2, 15, .1, 10., 3, 2.5)
    try:
        m = model(epoch)
        m.reset()
        env.reset_async([seed])
        env.recv_step(1)
        with open(tag + '.jsonl', 'w', buffering=1) as output, torch.no_grad():
            prev = None
            for k in range(12 if os.getenv('AUGMENT') else 500):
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

                state = curr if m._nx == 4 else torch.cat(
                    (curr, prev if prev is not None else curr), -1)
                prev = curr.clone()
                z, st = m.forward(state, par)
                plan = z.reshape(1, 16, m._nv)
                env.ctrl2act_async(z[:, m._nx:m._nx + 2].detach().clone())
                actions = env.recv_ctrl2act()
                env.step_async(actions)
                ids, _, _, term, trunc, info = env.recv_step()
                env.get_ego_state_async()
                actual = env.recv_egostate()[0].tolist()
                d = info[0]
                row = dict(k=k,
                           x=curr[0].tolist(),
                           actual=actual,
                           z=plan[0].tolist(),
                           status=SQPStatus(int(st[0])).name,
                           act=actions[0].tolist(),
                           psi=psi[0, :, 0].tolist(),
                           pref=pref[0].tolist(),
                           left=l[0].tolist(),
                           right=r[0].tolist(),
                           completion=float(d['route_completion']),
                           term=bool(term.item()),
                           trunc=bool(trunc.item()),
                           **{key: bool(d[key])
                              for key in ['arrive_dest', 'crash', 'out_of_road']})
                print(json.dumps(row), file=output)
                if k % 30 == 0: print(k, row['completion'])
                if row['term'] or row['trunc']: break
            print(k + 1, row['completion'], row['arrive_dest'], row['crash'], row['out_of_road'])
    finally:
        env.close()


if __name__ == '__main__': run('199', sys.argv[1])
