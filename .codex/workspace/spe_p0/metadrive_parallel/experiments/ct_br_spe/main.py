'''
Experiment Name: ctbr
frozen dynamic network, only train the cost & barrier.
'''


import sys


from diffmpc_cbf_cp import ParallelDiffMPCBF
from diffmpc_cbf_cp.utils import *
from ...env import ParallelEnv, get_config
from .trainer import Trainer
import torch
import numpy as np
from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from ...system import *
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
    nx: int   = 4
    nu: int   = 2
    nb: int   = 3 + 2
    nobs: int = nb - 2
    T: int    = 15
    m: int    = 2
    batch_size: int = 1
    L: float  = 4.51
    W: float  = 1.852
    vref: float = 10.0
    eps: float  = 1e-3
    delta_t: float = 5 * 0.02
    train_start_seed: int = 203
    num_scens: int = 1
    test_start_seed: int = train_start_seed
    num_scens_test: int = 1

    env = ParallelEnv(
        num = batch_size,
        config = get_config(num_scens, train_start_seed, False),
        nu = nu,
        T = T,
        delta_t = delta_t,
        vref = vref,
        nobs = nobs,
    )

    env_eval = ParallelEnv(
        num = 1,
        config = get_config(num_scens_test, test_start_seed, False),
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
        batch_size     = batch_size,
        cost           = cost,
        dynamic        = dynamic,
        barrier        = barrier,
        umin           = umin,
        umax           = umax,
        two_order_mode = 'heading',
        device         = device,
        dtype          = dtype,
    )

    mpc_eval = ParallelDiffMPCBF(
        nx             = nx,
        nu             = nu,
        nb             = nb,
        T              = T,
        m              = 2,
        batch_size     = 1,
        cost           = cost,
        dynamic        = dynamic,
        barrier        = barrier,
        umin           = umin,
        umax           = umax,
        two_order_mode = 'heading',
        device         = device,
        dtype          = dtype,
    )
    
    # build Trainer
    trainer = Trainer(
        env = env,
        env_eval = env_eval,
        mpc = mpc,
        mpc_eval = mpc_eval,
        delta_t = delta_t,
        N = 500,
        batch_size = batch_size,
        num_epoch = 1000,
        lr = 5e-4,
        loss_weight = [1.0, 0.5, 0.5],
        buffer_size = 48,
        dybuffer_size = 24,
        vref = vref,
        gamma = 0.2,
        eval_nums = 500,
        train_start_seed = train_start_seed,
        num_scens = num_scens,
        test_start_seed = test_start_seed,
        num_scens_test = num_scens_test,
        dtype = dtype,
        device = device,
        seed = 203,
    )
    try:
        open("trace.jsonl","w").close()
        mpc_eval.load_state_dict(torch.load("log/ct-br-spe/ckpt/ckpt.pt",weights_only=True)["state_dict"])
        print("EVAL",trainer.eval())
    finally:
        trainer._writer.close()
        env.close()
        env_eval.close()
    # lstot_el, lsply_el, lsdym_el = trainer.eval()
    # print(f'total: {lstot_el}, policy: {lsply_el}, dynamic: {lsdym_el}')


if __name__ == '__main__':
    main()