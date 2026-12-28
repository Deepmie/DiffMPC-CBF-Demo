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
    m: int    = 2
    batch_size: int = 1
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

    env = ParallelEnv(
        num = num_process,
        config = get_config(num_scens, train_start_seed, False),
        nx = nx,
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
    mpc = DmcfAdad(
        nx             = nx,
        nu             = nu,
        nb             = nb,
        T              = T,
        m              = 2,
        max_batch_size = batch_size,
        cost           = cost,
        dynamic        = dynamic,
        barrier        = barrier,
        umin           = umin,
        umax           = umax,
        two_order_mode = 'heading',
        device         = device,
        dtype          = dtype,
        slack_weight   = slack_weight,
        dynamic_hidden = 'nouse',
    )
    
    # build Trainer
    trainer = DyPreTrainer(
        env = env,
        mpc = mpc,
        delta_t = delta_t,
        N = 500,
        batch_size = batch_size,
        num_epoch = 200,
        lr = 5e-4,
        loss_weight = [1.0, 0.5, 0.5],
        buffer_size = 48,
        dybuffer_size = 24,
        vref = vref,
        aref = aref,
        gamma = 0.2,
        eval_nums = 500,
        train_start_seed = train_start_seed,
        num_scens = num_scens,
        test_start_seed = test_start_seed,
        num_scens_test = num_scens_test,
        dtype = dtype,
        device = device,
        tensorboard_log_path = EXPNAME,
    )
    try:
        trainer.train()
    finally:
        trainer._writer.close()
        env.close()
    # lstot_el, lsply_el, lsdym_el = trainer.eval()
    # print(f'total: {lstot_el}, policy: {lsply_el}, dynamic: {lsdym_el}')


if __name__ == '__main__':
    main()