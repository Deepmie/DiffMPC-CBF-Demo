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
    seeds=list(map(int,os.getenv("SEEDS","201,202,203,204,205").split(",")))
    bsz=len(seeds)
    L: float  = 4.51
    W: float  = 1.852
    vref = float(os.getenv("SPEED",10.))
    eps: float  = 1e-3
    delta_t: float = 5 * 0.02

    env = ParallelEnv(
        num = bsz,
        config = get_config(max(seeds)-min(seeds)+1, min(seeds), False),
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
    umax    = torch.tensor([ float(os.getenv("AMAX","5")),  pi/4], device=device, dtype=dtype)
    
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

    live=set(range(bsz))
    env.reset_async(seeds)
    ids, obses, _, _, _, info = env.recv_step()

    for k in range(int(os.getenv("LIMIT",200))):
        env.get_transitor_data_async()
        prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = env.recv_transitor()
        prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = np2ts(prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks, device=device, dtype=dtype)

        if os.getenv("NO"): masks.zero_()
        ref_mode=os.getenv("REF","")
        target,axis=vref,None
        if ref_mode:
            from ...reference import reference
            prefs,psirefs,nlefts,nrights,target=reference(
                prefs,psirefs,nlefts,nrights,poses,lengths,masks,delta_t,vref,
                curve=ref_mode in ("curve","both"),traffic=ref_mode in ("traffic","both"))
            axis=0
        if os.getenv("ROAD"):
            nlefts=nlefts-float(os.getenv("ROAD"))
            nrights=nrights-float(os.getenv("ROAD"))
        pctn = {
            'cost': {'pref': (prefs, 0), 'psiref': (psirefs, 0), 'vref': (target, axis)},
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
        ids0=sorted(live)
        env.step_async(actions[ids0],ids0)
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
        psi1=h[:,1,:3]-(1-mpc.g[:,0,:3,0])*h[:,0,:3]
        es,en,epsi=get_lateral_error(zeta_full[..., :nx],prefs,psirefs)
        obj=(_cw.view(1,-1,1)*(es.square()+en.square()+epsi.square()+(zeta_full[...,3:4]-vref).square())).mean((1,2))
        safe=h.clamp_max(0).square().sum(2).mean(1)
        for j,i in enumerate(ids):
            row=dict(t=k+1,target=float(target[i].item()) if ref_mode else vref,psi1=psi1[i].min().item(),road=h[i,:,3:].min().item(),seed=seeds[i],pred=obj[i].item(),safe=safe[i].item(),status=int(sqp_status[i]),u=u_envs[i].tolist(),
                lat=float(en[i,0,0]),speed=float(x_curr[i,3]),reward=rewards[j].item(),slack=slack[i,:,:3].max().item(),
                h=h[i,:,:3].min().item(),term=terminateds[j].item(),trunc=truncateds[j].item(),
                info={key:float(info[j][key]) for key in ('crash_vehicle','crash','out_of_road','arrive_dest','route_completion','velocity') if key in info[j]})
            rows.write(json.dumps(row)+"\n")
            if row['term'] or row['trunc']:
                live.remove(i)
                print('DONE',seeds[i],k+1,row['info'])
                env.reset_async([seeds[i]],[i]);env.recv_step();mpc.reset([int(i)])
        rows.flush()
        if k%10==9: print(k+1,live)
        if not live: break
    rows.close()
    env.close()


if __name__ == '__main__':
    main()