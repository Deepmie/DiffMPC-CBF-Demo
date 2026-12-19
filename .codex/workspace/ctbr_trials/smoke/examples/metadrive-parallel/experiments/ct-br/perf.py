'''
Experiment Name: ctbr
frozen dynamic network, only train the cost & barrier.
'''


import sys
sys.path.append('/home/deepmiemie/Projects/workspace/DiffMPC-CBF-Demo/examples/metadrive-parallel')

from diffmpc_cbf import ParallelDiffMPCBF
from diffmpc_cbf.utils import *
from env import ParallelEnv, get_config, render_kwargs
from trainer import Trainer
import torch
import numpy as np
from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from metadrive.utils.doc_utils import generate_gif
from system import *
import matplotlib.pyplot as plt
import random
from math import pi
from copy import deepcopy
import os

@torch.no_grad()
def main(seed: int = 42, max_steps: int = 1000):
    # basic environment set
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    device: torch.device = torch.device('cuda', index=0)
    dtype: torch.dtype = torch.float64
    nx: int   = 4
    nu: int   = 2
    nb: int   = 3 + 2
    nobs: int = nb - 2
    ntau = nx + nu
    T: int    = 15
    m: int    = 2
    bsz: int = 1
    L: float  = 4.51
    W: float  = 1.852
    vref: float = 10.0
    eps: float  = 1e-3
    delta_t: float = 5 * 0.02

    env = ParallelEnv(
        num = bsz,
        config = get_config(10, 201, False),
        nu = nu,
        T = T,
        delta_t = delta_t,
        vref = vref,
        nobs = nobs,
    )
    
    cost    = MetaDriveCost(nx, nu, nb, T, vref, device, dtype)
    dynamic = MetaDriveDynamic(nx, nu, T, L, delta_t, eps, device, dtype)
    barrier = MetaDriveBarrier(nx, nu, nb, T, m, L, W, eps, device, dtype)
    umin    = torch.tensor([-5.0, -pi/4], device=device, dtype=dtype)
    umax    = torch.tensor([ 5.0,  pi/4], device=device, dtype=dtype)
    
    # build MPC solver
    mpc = ParallelDiffMPCBF(
        nx             = nx,
        nu             = nu,
        nb             = nb,
        T              = T,
        m              = 2,
        batch_size     = bsz,
        cost           = cost,
        dynamic        = dynamic,
        barrier        = barrier,
        umin           = umin,
        umax           = umax,
        two_order_mode = 'heading',
        device         = device,
        dtype          = dtype,
    )

    nv = mpc._nv
    vardim = mpc._vardim

    env_seed = 203
    _cw = mpc._ones(T+1); _cw[-1] = 10.0
    w1, w2 = [1.0, 1.0]
    x_ls: List[Tensor]      = []
    b_ls: List[Tensor]      = []
    pref_ls: List[Tensor]   = []
    psiref_ls: List[Tensor] = []
    frames: List            = []

    eval_save_path = './log/ct-br/eval/'
    if not os.path.exists(eval_save_path): os.mkdir(eval_save_path)

    ckpt = torch.load('./log/ct-br/ckpt/ckpt.pt', weights_only=True)
    mpc.load_state_dict(ckpt['state_dict'])
    mpc.eval()
    mpc.reset()
    env.reset_async([env_seed])
    ids, obses, _, _, _, info = env.recv_step()

    for k in range(max_steps):
        env.get_transitor_data_async()
        prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = env.recv_transitor()
        prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = np2ts(prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks, device=device, dtype=dtype)

        pctn = {
            'cost': {'pref': (prefs, 0), 'psiref': (psirefs, 0), 'vref': (vref, None)},
            'barrier': {
                'pvc': (poses, 0), 'psivc': (headings, 0), 'lenvc': (lengths, 0), 'widvc': (widths, 0), 'maskvc': (masks, 0),
                'pref': (prefs, 0), 'psiref': (psirefs, 0), 'nleft': (nlefts, 0), 'nright': (nrights, 0),
            },
        }
        params = SystemParams(pctn)

        # get ego curr state
        env.get_ego_state_async()
        ego_states = env.recv_egostate() # (b, nx)
        x_curr = mpc._tensor(ego_states) # (b, nx)

        # solve mpc
        zeta, sqp_status = mpc.forward(x_curr, params) # (b, vd)
        pad = zeta.new_zeros(bsz, (T+1) * nv - vardim)
        zeta_full = torch.concat([zeta, pad], dim=-1).view(bsz, T+1, nv) # (b, T+1, nv)

        # interaction with parallel env
        u_envs = zeta[:, nx: ntau].detach().clone() # (b, nu)
        env.ctrl2act_async(u_envs)
        actions = env.recv_ctrl2act()
        env.step_async(actions)
        ids, obses, rewards, terminateds, truncateds, info = env.recv_step()
        
        # get ego next state
        env.get_ego_state_async()
        ego_states = env.recv_egostate() # (b, nx)

        x_ls.append(zeta_full[..., :nx]) # (b, T+1, nx)
        b_ls.append(mpc._barrier.forward(zeta_full[..., :nx], mpc.tcon(params['barrier'], 'full'))) # (b, T+1, nb)
        pref_ls.append(prefs) # (b, T+1, 2)
        psiref_ls.append(psirefs) # (b, T+1, 1)

        env.render({**render_kwargs, 'text': {'step': k}})
        frames.append(env.recv_render()[0])
        if (terminateds | truncateds).item(): break

    x_ts = torch.concat(x_ls, dim=0) # (bt, T+1, nx)
    b_ts = torch.concat(b_ls, dim=0) # (bt, T+1, nb)
    pref_ts = torch.concat(pref_ls, dim=0) # (bt, T+1, 2)
    psiref_ts = torch.concat(psiref_ls, dim=0) # (bt, T+1, 1)

    # compute policy
    es, en, epsi = get_lateral_error(x_ts, pref_ts, psiref_ts)
    obj_sums = (_cw.view(1, T+1, 1) * (
        es.square() + en.square() + epsi.square() + (x_ts[..., 3: 4] - vref).square()
    )) # (bf, T+1, 1)
    safe_sums = (torch.nn.functional.relu(-b_ts)).square() # (bf, T+1, nb)
    loss_policy = w1 * obj_sums.mean() + w2 * safe_sums.sum(dim=-1).mean()
    
    print(dict(seed=env_seed, steps=k+1, capped=not bool((terminateds | truncateds).item()),
               timeout=bool(truncateds.item()), arrived=info[0]['arrive_dest'], crash=info[0]['crash'],
               out=info[0]['out_of_road'], yellow=info[0]['yellow'], completion=info[0]['route_completion'],
               predicted_loss=loss_policy.item()))
    env.close()
    generate_gif(frames, os.path.join(eval_save_path, 'demo.gif'))


if __name__ == '__main__':
    main()