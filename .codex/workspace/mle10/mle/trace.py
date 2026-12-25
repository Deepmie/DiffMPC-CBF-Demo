import json
'''
Experiment Name: ctbr
frozen dynamic network, only train the cost & barrier.
'''


import sys

from diffmpc_cbf_cp import ParallelDiffMPCBF, DmcfAdo, DmcfAdap
from diffmpc_cbf_cp.utils import *
from .env import ParallelEnv, get_config, render_kwargs
from .trainer import Trainer
import torch
import numpy as np
from numpy import ndarray
from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from metadrive.utils.doc_utils import generate_gif
import mediapy
from .system import *
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle
from matplotlib.axes import Axes
import random
from math import pi
from copy import deepcopy
import os
from tqdm import tqdm

def rgb(frame: ndarray) -> ndarray:
    frame = np.asarray(frame)
    if frame.ndim == 3 and frame.shape[-1] == 4:
        frame = frame[..., :3]
    if frame.dtype != np.uint8:
        if np.issubdtype(frame.dtype, np.floating) and float(frame.max()) <= 1.0:
            frame = frame * 255.0
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frame)


def current_hocbf(br: Tensor, gamma: Tensor) -> Tuple[ndarray, ndarray]:
    '''
    Arguments:
        br[b, T+1, nb]
        gamma[b, T, nb, m]
    Return t=0：
        psi[b, nb, m]
        penalty[b, nb, m]
    '''
    psi = br
    orders: List[Tensor] = []
    for i in range(gamma.shape[-1]):
        g = gamma[:, :psi.shape[1]-1, :, i] # (b, T, nb)
        psi = psi[:, 1:] - (1.0 - g) * psi[:, :-1] # (b, T, nb)
        orders.append(psi[:, 0])
    return torch.stack(orders, dim=0).permute(1, 2, 0).detach().cpu().numpy(), gamma[:, 0].detach().cpu().numpy(),
    
def ts2txt(ts: Tensor) -> str:
    lt = ts.detach().cpu().numpy().tolist()
    return ', '.join([f'{l:.3f}' for l in lt])

def generate_video(frames, path: str, duration_ms: float = 100) -> None:
    mediapy.write_video(path, frames, fps=1000.0 / duration_ms)

def render_data_panel(step: int, psi: ndarray, gamma: ndarray, height: int, width: int) -> np.ndarray:
    '''
    Arguments:
        - psi[nb, m]
        - gamma[nb, m]
    '''
    nb, m = psi.shape
    names = [f'veh{i}' for i in range(nb-2)] + ['left', 'right']
    dpi = 100
    fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor='#f7f8fa')
    canvas = FigureCanvasAgg(fig)
    ax: Axes = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    
    ax.text(0.05, 0.955, f'step {step}', fontsize=20, fontweight='bold', va='top', color='#111111', fontfamily='DejaVu Sans')
    ax.plot([0.05, 0.95], [0.905, 0.905], color='#d0d4da', lw=1.2)
    headers = ['barrier'] + [f'$\\psi_{k}$' for k in range(1, m + 1)] + [f'$\\gamma_{k}$' for k in range(1, m + 1)]
    ncol = len(headers)
    x0, x1 = 0.05, 0.95
    xs = [x0 + (x1 - x0) * (i + 0.5) / ncol for i in range(ncol)]
    top, bot = 0.84, 0.08
    pitch = (top - bot) / nb
    
    for x, header in zip(xs, headers):
        ax.text(x, top + 0.035, header, ha='center', va='center', fontsize=16, color='#333333')
    
    for j, name in enumerate(names):
        y = top - (j + 0.5) * pitch
        ax.add_patch(Rectangle(
            (x0, y - 0.42 * pitch), x1 - x0, 0.84 * pitch,
            facecolor='#eef1f4' if j % 2 == 0 else '#f7f8fa',
            edgecolor='none', zorder=0,
        ))
        texts = [name] + [f'{psi[j, k]:+.3f}' for k in range(m)] + [f'{gamma[j, k]:.3f}' for k in range(m)]
        
        for c, (x, text) in enumerate(zip(xs, texts)):
            color = '#c0392b' if 1 <= c <= m and psi[j, c-1] < 0 else '#111111'
            ax.text(x, y, text, ha='center', va='center', fontsize=15, color=color, fontweight='bold' if c == 0 else 'normal', zorder=1)
    
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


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
    N: int    = 500
    m: int    = 2
    bsz: int = 10
    start_seed: int = 201
    seeds = [start_seed + i for i in range(bsz)]
    L_body = 4.515 
    L_wb   = 2.46894
    lr     = 1.4166
    yaw_gain = 0.55
    W: float  = 1.852
    vref: float = 10.0
    aref: float = 2.5
    eps: float  = 1e-3
    road_margin: float = 0.15
    delta_t: float = 5 * 0.02
    loss_weight = [1.0, 0.5, 0.5]
    slack_weight = [1e3, 1e3]

    env = ParallelEnv(
        num = bsz,
        config = get_config(bsz, start_seed, False),
        nu = nu,
        T = T,
        delta_t = delta_t,
        vref = vref,
        nobs = nobs,
        aref = aref,
        seeds = seeds,
    )
    
    cost    = MetaDriveCost(nx, nu, nb, T, vref, device, dtype)
    dynamic = MetaDriveDynamic(nx, nu, T, L_wb, lr, delta_t, yaw_gain, eps, device, dtype)
    barrier = MetaDriveBarrier(nx, nu, nb, T, m, L_body, W, eps, delta_t, road_margin, device, dtype)
    umin    = torch.tensor([-5.0, -40.0 * pi / 180.0], device=device, dtype=dtype)
    umax    = torch.tensor([ 2.8,  40.0 * pi / 180.0], device=device, dtype=dtype)
    
    # build MPC solver
    mpc = DmcfAdap(
        nx             = nx,
        nu             = nu,
        nb             = nb,
        T              = T,
        m              = 2,
        max_batch_size = bsz,
        cost           = cost,
        dynamic        = dynamic,
        barrier        = barrier,
        umin           = umin,
        umax           = umax,
        two_order_mode = 'heading',
        device         = device,
        dtype          = dtype,
        slack_weight   = slack_weight,
    )

    nv = mpc._nv
    vardim = mpc._vardim

    env_seed = 203
    _cw = mpc._ones(T+1); _cw[-1] = 10.0
    w1, w2, w3 = loss_weight
    valid_ls: List[Tensor]  = []
    x_ls: List[Tensor]      = []
    b_ls: List[Tensor]      = []
    pref_ls: List[Tensor]   = []
    psiref_ls: List[Tensor] = []
    vref_ls: List[Tensor]   = []
    frames: List[List]      = [[] for _ in range(bsz)]
    outcomes: List[Dict]    = []
    steps: List[Dict] = [dict() for _ in range(bsz)]
    episode_lens = np.zeros(bsz, dtype=np.int32)
    converged_nums = np.zeros(bsz, dtype=np.int32)


    tag = os.getenv('TAG','base')
    output=open(tag+'.jsonl','w',buffering=1)
    mpc._dynamic.requires_grad_(False)
    ckpt = torch.load('../../../log/ct-br-spe/ckpt/epoch_199.pt', weights_only=True)
    mpc.load_state_dict(ckpt['state_dict'])
    
    mpc.reset()
    env.reset_async()
    ids, obses, _, _, _, info = env.recv_step()
    undone_ids = list(range(bsz))

    for k in range(int(os.getenv('LIMIT',N))):
        env.get_transitor_data_async(undone_ids)
        prefs, psirefs, nlefts, nrights, vrefs, poses, headings, lengths, widths, masks = env.recv_transitor()
        prefs, psirefs, nlefts, nrights, vrefs, poses, headings, lengths, widths, masks = np2ts(prefs, psirefs, nlefts, nrights, vrefs, poses, headings, lengths, widths, masks, device=device, dtype=dtype)

        pctn = {
            'cost': {'pref': (prefs, 0), 'psiref': (psirefs, 0), 'vref': (vrefs, 0)},
            'barrier': {
                'pvc': (poses, 0), 'psivc': (headings, 0), 'lenvc': (lengths, 0), 'widvc': (widths, 0), 'maskvc': (masks, 0),
                'pref': (prefs, 0), 'psiref': (psirefs, 0), 'nleft': (nlefts, 0), 'nright': (nrights, 0),
            },
        }
        params = SystemParams(pctn)

        # get ego curr state
        env.get_ego_state_async(undone_ids)
        ego_states = env.recv_egostate() # (b, nx)
        x_curr = mpc._tensor(ego_states) # (b, nx)

        # solve mpc
        zeta, sqp_status = mpc.forward(x_curr, params, env_ids=undone_ids) # (b, vd)
        pad = zeta.new_zeros(zeta.shape[0], (T+1) * nv - vardim)
        zeta_full = torch.concat([zeta, pad], dim=-1).view(zeta.shape[0], T+1, nv) # (b, T+1, nv)

        # render
        x = zeta_full[..., :nx]
        gamma = mpc._gamma
        br = mpc._barrier.forward(x, mpc.tcon(params['barrier'], 'full')) # (b, T+1, nb)
        psi_curr, gamma_curr = current_hocbf(br, gamma) # [b, nb, m], [b, nb, m]
        # interaction with parallel env
        u_envs = zeta[:, nx: ntau].detach().clone() # (b, nu)
        env.ctrl2act_async(u_envs, undone_ids)
        actions = env.recv_ctrl2act()
        env.step_async(actions, undone_ids)
        ids, obses, rewards, terminateds, truncateds, info = env.recv_step()
        
        # get ego next state
        # env.get_ego_state_async()
        # ego_states = env.recv_egostate() # (b, nx)
        
        valid: Tensor = (sqp_status == SQPStatus.CONVERGED.value)
        assert list(ids)==list(undone_ids)
        for j,(i,d) in enumerate(zip(ids,info)):
            row=dict(seed=seeds[i],k=k,st=SQPStatus(int(sqp_status[j])).name,x=x_curr[j].tolist(),z=zeta_full[j].tolist(),act=actions[j].tolist(),pref=prefs[j].tolist(),psi=psirefs[j,:,0].tolist(),vr=vrefs[j,:,0].tolist(),left=nlefts[j].tolist(),right=nrights[j].tolist(),b=br[j].tolist(),g=gamma[j].tolist(),psi_curr=psi_curr[j].tolist(),completion=float(d['route_completion']),term=bool(terminateds[j]),trunc=bool(truncateds[j]),**{key:bool(d[key]) for key in ['arrive_dest','crash','crash_vehicle','out_of_road','yellow','white','sidewalk','onlane']},actual=d['actual'],lane=d['lane'])
            print(json.dumps(row),file=output)
            if row['term'] or row['trunc']:print('end',seeds[i],k+1,row['completion'],row['st'],row['arrive_dest'],row['out_of_road'],row['yellow'],row['white'],flush=True)
        if k%10==0:print('step',k,flush=True)
        valid_ls.append(valid)

        x_ls.append(x) # (b, T+1, nx)
        b_ls.append(br) # (b, T+1, nb)
        pref_ls.append(prefs) # (b, T+1, 2)
        psiref_ls.append(psirefs) # (b, T+1, 1)
        vref_ls.append(vrefs) # (b, T+1, 1)
        episode_lens[ids] += 1
        converged_nums[ids] += valid.detach().cpu().numpy().astype(np.int64)

        for i, item in zip(ids, info): steps[i] = item

        dones = (terminateds | truncateds).flatten() # (b, )
        undone_ids = ids[~dones]
        if len(undone_ids) == 0: break


    safe_arrive: int = 0
    crash: int = 0
    out: int = 0
    completion: float = 0.0

    for step in steps:
        safe_arrive += float(bool(step['arrive_dest']) and not bool(step['crash']) and not bool(step["out_of_road"]))
        crash += float(bool(step['crash_vehicle']))
        out += float(bool(step['out_of_road']))
        completion += float(step['route_completion'])

    outcomes.append(dict(
        epoch       = 0,
        episode_len = float(episode_lens.mean()),
        safe_arrive = safe_arrive / len(steps),
        crash       = crash / len(steps),
        out         = out / len(steps),
        completion  = completion / len(steps),
        sqp_sr      = float((converged_nums / episode_lens).mean()),
    ))

    x_ts = torch.concat(x_ls, dim=0) # (bt, T+1, nx)
    b_ts = torch.concat(b_ls, dim=0) # (bt, T+1, nb)
    pref_ts = torch.concat(pref_ls, dim=0) # (bt, T+1, 2)
    psiref_ts = torch.concat(psiref_ls, dim=0) # (bt, T+1, 1)
    vref_ts = torch.concat(vref_ls, dim=0) # (bt, T+1, 1)

    # compute policy
    es, en, epsi = get_lateral_error(x_ts, pref_ts, psiref_ts)
    obj_sums = (_cw.view(1, T+1, 1) * (
        es.square() + en.square() + epsi.square() + (x_ts[..., 3: 4] - vref_ts).square()
    )) # (bf, T+1, 1)
    # safety
    bvc = b_ts[..., :nobs]
    brd = b_ts[..., nobs:]
    loss_vc = torch.relu(0.5 - bvc).square()
    loss_rd = torch.relu(-brd).square()
    valid = torch.concat(valid_ls)
    loss_policy = w1 * obj_sums[valid].mean() + w2 * loss_vc[valid].sum(dim=-1).mean() + w3 * loss_rd[valid].sum(dim=-1).mean()
    print(outcomes)
    print('policy',float(loss_policy),'track',float(obj_sums[valid].mean()),'veh',float(loss_vc[valid].sum(-1).mean()),'road',float(loss_rd[valid].sum(-1).mean()))
    output.close()
    env.close()
    loss_policy.backward()
    for m in (mpc._cost,mpc._barrier.vhgm_net,mpc._barrier.rdgm_net):
        g=torch.cat([p.grad.flatten() for p in m.parameters()])
        print('grad',float(g.norm()),torch.isfinite(g).all().item())
if __name__=='__main__':main()
