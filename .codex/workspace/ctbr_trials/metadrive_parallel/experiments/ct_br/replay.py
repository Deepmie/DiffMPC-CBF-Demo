'''
Experiment Name: ctbr
frozen dynamic network, only train the cost & barrier.
'''


import sys


from diffmpc_cbf_cp import ParallelDiffMPCBF
from diffmpc_cbf_cp.utils import *
from ...env import ParallelEnv, get_config, render_kwargs
from .trainer import Trainer
import torch
import numpy as np
from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from metadrive.utils.doc_utils import generate_gif
from ...system import *
import matplotlib.pyplot as plt
import random
from math import pi
from copy import deepcopy
import os

@torch.no_grad()
def main(seed: int = 42):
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

    env_seed = int(os.getenv("SEED",203))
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
    initial=deepcopy(mpc.state_dict())
    if not os.getenv("INIT"):
        mpc.load_state_dict(ckpt['state_dict'])
    for key,v in mpc.state_dict().items():
        print("delta", key,(v-initial[key]).norm().item())
    mpc.eval()
    barrier.extra_length=float(os.getenv("EL",0))
    barrier.extra_width=float(os.getenv("EW",0))
    import json
    rows=open(os.getenv("OUT","trace")+".jsonl","w")
    if os.getenv("WEIGHT"):
        mpc._slack_weight=[float(os.getenv("WEIGHT"))]*2
    if os.getenv("MARGIN"):
        barrier._L+=float(os.getenv("MARGIN"))*2
        barrier._W+=float(os.getenv("MARGIN"))*2
    if os.getenv("NO"):
        barrier._no=True
    original=barrier._get_gamma
    def gamma(*args):
        val=original(*args)
        if os.getenv("GAMMA"): val[:,:,:3]=float(os.getenv("GAMMA"))
        mpc.g=val
        return val
    barrier._get_gamma=gamma
    mpc.reset()
    env.reset_async([env_seed])
    ids, obses, _, _, _, info = env.recv_step()

    for k in range(int(os.getenv("LIMIT",200))):
        env.get_transitor_data_async()
        prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = env.recv_transitor()
        prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = np2ts(prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks, device=device, dtype=dtype)

        if os.getenv("NO"): masks.zero_()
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

        h=b_ls[-1]
        raw=bmv(mpc._brwt,h.mT).mT
        slack=zeta_full[:,:mpc._Tm,ntau:]
        row=dict(t=k+1,state=x_curr[0],u=u_envs[0],act=actions[0].tolist(),nxt=ego_states[0].tolist(),
                 plan=zeta_full[0,:,:nx],status=int(sqp_status.item()),mask=masks[0],ob=poses[0],oyaw=headings[0],
                 length=lengths[0],width=widths[0],ref=prefs[0],yaw=psirefs[0],h=h[0],cbf=raw[0],
                 slack=slack[0],gamma=mpc.g[0],reward=rewards.item(),term=terminateds.item(),trunc=truncateds.item(),
                 info={key:float(info[0][key]) for key in ('crash_vehicle','crash','out_of_road','arrive_dest','route_completion','velocity') if key in info[0]})
        rows.write(json.dumps(row,default=lambda x:x.tolist())+"\n")
        rows.flush()
        if k%10==9 or (terminateds | truncateds).item(): print(k+1,sqp_status.tolist(),row["info"])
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
    
    print(loss_policy.item())
    rows.close()
    env.close()


if __name__ == '__main__':
    main()