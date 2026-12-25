'''
Experiment Name: ctbr
frozen dynamic network, only train the cost & barrier.
'''


from pathlib import Path
from datetime import datetime
import sys

from diffmpc_cbf_cp import DmcfAdap
from diffmpc_cbf_cp.utils import *
from .env import ParallelEnv, get_config
from .trainer import Trainer
import torch
import numpy as np
from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from .system import *
import matplotlib.pyplot as plt
import random
from math import pi
from copy import deepcopy

def main(seed: int = 42, *, start_seed=201, epochs=1, horizon=500, learning_rate=1e-5,
         init_from='log/ct-br-spe/ckpt/epoch_199.pt', output_root='log/ct-br-mle'):
    # Load weights only. The first rollout can be compared with perf-mle.py.
    weights = torch.load(init_from, map_location='cpu', weights_only=True)['state_dict'] if init_from else None
    run = Path(output_root) / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True, exist_ok=False)
    print('Run directory', run)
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
    T: int    = 15
    m: int    = 2
    L: float  = 4.515
    W: float  = 1.852
    vref: float = 10.0
    eps: float  = 1e-3
    delta_t: float = 5 * 0.02
    train_start_seed: int = start_seed
    num_scens: int = 10
    test_start_seed: int = train_start_seed
    num_scens_test: int = 10
    batch_size: int = num_scens
    num_process: int = batch_size
    seeds: List[int] = [train_start_seed+i for i in range(num_scens)]

    env = ParallelEnv(
        num = num_process,
        config = get_config(num_scens, train_start_seed, False),
        nu = nu,
        T = T,
        delta_t = delta_t,
        vref = vref,
        nobs = nobs,
        aref = 2.5,
        seeds = seeds,
    )
    
    cost    = MetaDriveCost(nx, nu, nb, T, vref, device, dtype)
    dynamic = MetaDriveDynamic(nx, nu, T, 2.46894, 1.4166, delta_t, 0.55, eps, device, dtype)
    barrier = MetaDriveBarrier(nx, nu, nb, T, m, L, W, eps, delta_t, 0.15, device, dtype)
    umin    = torch.tensor([-5.0, -40 * pi / 180], device=device, dtype=dtype)
    umax    = torch.tensor([ 2.8,  40 * pi / 180], device=device, dtype=dtype)
    
    # build MPC solver
    mpc = DmcfAdap(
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
        slack_weight   = [1e3, 1e3],
        two_order_mode = 'heading',
        device         = device,
        dtype          = dtype,
    )
    
    if weights is not None:
        mpc.load_state_dict(weights)
    # build Trainer
    trainer = Trainer(
        env = env,
        mpc = mpc,
        delta_t = delta_t,
        N = horizon,
        batch_size = batch_size,
        num_epoch = epochs,
        lr = learning_rate,
        train_log_path = str(run / 'train.txt'),
        tensorboard_log_path = str(run / 'events'),
        checkpoint_path = str(run / 'ckpt'),
        loss_weight = [1.0, 0.5, 0.5],
        buffer_size = 48,
        dybuffer_size = 24,
        vref = vref,
        aref = 2.5,
        gamma = 0.2,
        eval_nums = 500,
        train_start_seed = train_start_seed,
        num_scens = num_scens,
        test_start_seed = test_start_seed,
        num_scens_test = num_scens_test,
        dtype = dtype,
        device = device,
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