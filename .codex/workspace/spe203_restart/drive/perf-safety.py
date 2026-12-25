'''
Experiment Name: ctbr
frozen dynamic network, only train the cost & barrier.
'''


import sys
from datetime import datetime
import json

from diffmpc_cbf_cp import ParallelDiffMPCBF, DmcfAdo, SQPStatus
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
        psi[nb, m]
        penalty[nb, m]
    '''
    psi = br
    orders: List[Tensor] = []
    for i in range(gamma.shape[-1]):
        g = gamma[:, :psi.shape[1]-1, :, i] # (b, T, nb)
        psi = psi[:, 1:] - (1.0 - g) * psi[:, :-1] # (b, T, nb)
        orders.append(psi[0, 0])
    return torch.stack(orders, dim=0).permute(1, 0).detach().cpu().numpy(), gamma[0, 0].detach().cpu().numpy(),
    
def ts2txt(ts: Tensor) -> str:
    lt = ts.detach().cpu().numpy().tolist()
    return ', '.join([f'{l:.3f}' for l in lt])

def generate_video(frames, path: str, duration_ms: float = 100) -> None:
    mediapy.write_video(path, frames, fps=1000.0 / duration_ms)

def render_data_panel(step: int, vids: List, psi: ndarray, gamma: ndarray, height: int, width: int) -> np.ndarray:
    '''
    Arguments:
        - psi[nb, m]
        - gamma[nb, m]
    '''
    nb, m = psi.shape
    labels = [str(s) for s in vids]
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


def main(seed: int = 42, *, env_seed=203, checkpoint='../../../log/ct-br-spe/ckpt/epoch_199.pt'):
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
    L_body = 4.515 
    L_wb   = 2.46894
    lr     = 1.4166
    yaw_gain = 0.55
    W: float  = 1.852
    vref: float = 10.0
    aref: float = 2.5
    eps: float  = 1e-3
    delta_t: float = 5 * 0.02
    loss_weight = [1.0, 0.5, 0.5]

    env = ParallelEnv(
        num = bsz,
        config = get_config(1, env_seed, False),
        nu = nu,
        T = T,
        delta_t = delta_t,
        vref = vref,
        nobs = nobs,
        aref = aref,
    )
    
    cost    = MetaDriveCost(nx, nu, nb, T, vref, device, dtype)
    dynamic = MetaDriveDynamic(nx, nu, T, L_wb, lr, delta_t, yaw_gain, eps, device, dtype)
    barrier = MetaDriveBarrier(nx, nu, nb, T, m, L_body, W, eps, delta_t, device, dtype)
    umin    = torch.tensor([-5.0, -40.0 * pi / 180.0], device=device, dtype=dtype)
    umax    = torch.tensor([ 2.8,  40.0 * pi / 180.0], device=device, dtype=dtype)
    
    # build MPC solver
    mpc = DmcfAdo(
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

    _cw = mpc._ones(T+1); _cw[-1] = 10.0
    w1, w2, w3 = loss_weight
    x_ls: List[Tensor]      = []
    b_ls: List[Tensor]      = []
    pref_ls: List[Tensor]   = []
    psiref_ls: List[Tensor] = []
    vref_ls: List[Tensor]   = []
    frames: List            = []

    eval_save_path = os.path.join('./log/ct-br-spe/eval', datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    os.makedirs(eval_save_path, exist_ok=False)
    print(f'Evaluation directory {eval_save_path}')
    valid_ls, mask_ls, steps = [], [], []
    
    # ckpt = torch.load('./log/ct-br-spe/ckpt/ckpt.pt', weights_only=True)
    ckpt = torch.load(checkpoint, weights_only=True, map_location='cpu')
    mpc.load_state_dict(ckpt['state_dict'])
    mpc.reset()
    env.reset_async([env_seed])
    ids, obses, _, _, _, info = env.recv_step()

    for k in tqdm(range(500)):
        env.get_transitor_data_async()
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
        env.get_ego_state_async()
        ego_states = env.recv_egostate() # (b, nx)
        x_curr = mpc._tensor(ego_states) # (b, nx)

        # solve mpc
        zeta, sqp_status = mpc.forward(x_curr, params) # (b, vd)
        pad = zeta.new_zeros(bsz, (T+1) * nv - vardim)
        zeta_full = torch.concat([zeta, pad], dim=-1).view(bsz, T+1, nv) # (b, T+1, nv)

        # render
        gamma = mpc._gamma
        br = mpc._barrier.forward(zeta_full[..., :nx], mpc.tcon(params['barrier'], 'full')) # (b, T+1, nb)
        psi_curr, gamma_curr = current_hocbf(br, gamma)
        env.render(render_kwargs)
        view = rgb(env.recv_render()[0])
        panel = render_data_panel(k, env._vids[0], psi_curr, gamma_curr, view.shape[0], view.shape[1])
        frames.append(np.concatenate([view, panel], axis=1))
        
        # interaction with parallel env
        u_envs = zeta[:, nx: ntau].detach().clone() # (b, nu)
        env.ctrl2act_async(u_envs)
        actions = env.recv_ctrl2act()
        env.step_async(actions)
        ids, obses, rewards, terminateds, truncateds, info = env.recv_step()
        
        # get ego next state
        env.get_ego_state_async()
        ego_states = env.recv_egostate() # (b, nx)
        
        status = SQPStatus(sqp_status.item())
        valid_ls.append(status == SQPStatus.CONVERGED)
        mask_ls.append(masks)
        steps.append(dict(k=k, status=status.name, x=x_curr[0].tolist(),
                          action=actions[0].tolist(), psi=psi_curr.tolist(),
                          gamma=gamma_curr.tolist(), completion=float(info[0]['route_completion'])))
        x_ls.append(zeta_full[..., :nx]) # (b, T+1, nx)
        b_ls.append(br) # (b, T+1, nb)
        pref_ls.append(prefs) # (b, T+1, 2)
        psiref_ls.append(psirefs) # (b, T+1, 1)
        vref_ls.append(vrefs) # (b, T+1, 1)

        if (terminateds | truncateds).item(): break
    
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
    valid = torch.tensor(valid_ls, dtype=torch.bool, device=device)
    d = info[0]
    result = dict(seed=env_seed, checkpoint=str(checkpoint), slack=mpc._slack_weight,
                  length=len(steps), sqp_converged=sum(valid_ls), loss=None,
                  completion=float(d['route_completion']), crash=bool(d['crash']),
                  out=bool(d['out_of_road']), terminated=bool(terminateds.item()),
                  truncated=bool(truncateds.item()),
                  safe_arrive=bool(d['arrive_dest'] and not d['crash'] and not d['out_of_road']))
    if valid.any():
        def risk(br, margin, mask=None):
            values = torch.relu(margin - br[:, 1:]).square()
            if mask is not None:
                values = values * mask.unsqueeze(1)
            peaks = values.amax(dim=(1, 2))
            return 0.3 * peaks.mean() + 0.7 * peaks.topk(max(1, peaks.numel() // 10)).values.mean()
        vehicle = risk(b_ts[valid, :, :nobs], 0.5, torch.cat(mask_ls)[valid])
        road = risk(b_ts[valid, :, nobs:], 0.2)
        result['loss'] = (w1 * obj_sums[valid].mean() + w2 * vehicle + w3 * road).item()
    print(result)
    with open(os.path.join(eval_save_path, 'metrics.json'), 'w') as stream:
        json.dump(dict(result=result, steps=steps), stream, indent=2)
    # generate_gif(frames, os.path.join(eval_save_path, 'demo.gif'), duration=100)
    generate_video(frames, os.path.join(eval_save_path, 'demo.mp4'), duration_ms=100)
    print('finished')

    env.close()

if __name__ == '__main__':
    main()