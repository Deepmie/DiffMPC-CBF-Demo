'''
Experiment Name: ctbr
frozen dynamic network, only train the cost & barrier.
'''

import sys
sys.path.append('examples/metadrive-parallel')
sys.path.append('examples/metadrive-parallel/experiments/dy-ctbr-mle')

from diffmpc_cbf_cp import DmcfAdad
from diffmpc_cbf_cp.utils import *
from .env import ParallelEnv, get_config
from .trainer import Trainer
import torch
import numpy as np
from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from .system import *
from .predy.trainer import DyPreTrainer
import matplotlib.pyplot as plt
import random
from math import pi
from copy import deepcopy

def main(seed: int = 42):
    # basic environment set
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    device: torch.device = torch.device('cuda', index=0)
    dtype: torch.dtype = torch.float64
    nx: int   = 7
    nu: int   = 2
    nb: int   = 3 + 2
    nobs: int = nb - 2
    T: int    = 15
    N: int    = 500
    m: int    = 2
    batch_size: int = 4
    L_body = 4.515 
    L_wb   = 2.46894
    lr     = 1.4166
    yaw_gain = 0.55
    W: float  = 1.852
    vref: float = 10.0
    aref: float = 2.5
    eps: float  = 1e-3
    delta_t: float = 5 * 0.02
    road_margin: float = 0.15
    slack_weight = [1e3, 1e3]

    train_start_seed: int = 203
    num_scens: int = 10
    test_start_seed: int = train_start_seed
    num_scens_test: int = 10
    batch_size: int = num_scens
    num_process: int = batch_size
    seeds: List[int] = [train_start_seed+i for i in range(num_scens)]
    EXPNAME = f'dy-ctbr-mle{train_start_seed}+{num_scens}'

    env_idm = ParallelEnv(
        num = num_process,
        config = get_config(num_scens, train_start_seed, True),
        nx = nx,
        nu = nu,
        T = T,
        delta_t = delta_t,
        vref = vref,
        nobs = nobs,
        aref = aref,
        seeds = seeds,
    )

    env_idm.reset_async()
    ids, obses, _, _, _, info = env_idm.recv_step(batch_size)
    undone_ids = np.arange(0, batch_size, dtype=np.int32)
    delta_prev = torch.zeros([batch_size, 1], dtype=dtype, device=device)
    actions = np.zeros([batch_size, nu])
    
    env_ls: List[Tensor] = []
    x_ls: List[Tensor] = []
    y_ls: List[Tensor] = []

    for k in range(N):
        env_idm.get_ego_state_async(undone_ids)
        ego_states = env_idm.recv_egostate() # (bud, nx-1)
        x_curr = torch.as_tensor(ego_states, dtype=dtype, device=device) # (bud, nx-1)
        x_curr = torch.concat([x_curr, delta_prev[undone_ids]], dim=-1) # (bud, nx)

        env_idm.step_async(actions, undone_ids)
        ids, obses, rewards, terminateds, truncateds, info = env_idm.recv_step()

        env_idm.act2ctrl_async(undone_ids)
        controls = env_idm.recv_act2ctrl() # (bud, nu)
        u_curr = torch.as_tensor(controls, dtype=dtype, device=device) # (bud, nu)
        delta_prev[undone_ids] = u_curr[:, 1:2] # (bud, 1)
        x_curr_tau = torch.concat([x_curr, u_curr], dim=-1) # (bud, ntau)

        env_idm.get_ego_state_async(undone_ids)
        ego_states = env_idm.recv_egostate() # (bud, nx-1)
        x_next = torch.as_tensor(ego_states, dtype=dtype, device=device) # (bud, nx-1)
        x_next = torch.concat([x_next, delta_prev[undone_ids]], dim=-1) # (bud, nx)

        idsts = torch.tensor(ids, dtype=dtype, device=device)
        env_ls.append(idsts) # (bv, )
        x_ls.append(x_curr_tau) # (bud, ntau)
        y_ls.append(x_next) # (bud, nx)
        dones = (terminateds | truncateds).flatten() # (bud, )
        undone_ids = ids[~dones]
        if len(undone_ids) == 0: break

    envts = torch.concat(env_ls, dim=0).unsqueeze(-1) # (N, 1)
    xts = torch.concat(x_ls, dim=0) # (N, ntau)
    yts = torch.concat(y_ls, dim=0) # (N, nx)

    fig, ax = plt.subplots(figsize=(10, 8))

    yents = yts[(envts == 3.0).flatten()].detach().cpu().numpy()
    ax.plot(yents[:, 0], yents[:, 1])
    # fig.savefig('examples/metadrive-parallel/experiments/dy-ctbr-mle/idm-demo.png')

if __name__ == '__main__':
    main()