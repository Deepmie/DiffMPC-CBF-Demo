from diffmpc_cbf_cp import ParallelDiffMPCBF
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
    batch_size: int = 4
    L: float  = 4.51
    W: float  = 1.852
    vref: float = 10.0
    eps: float  = 1e-3
    delta_t: float = 5 * 0.02

    env = ParallelEnv(
        num = 4,
        config = get_config(seed),
        nu = nu,
        T = T,
        delta_t = delta_t,
        vref = vref,
        nobs = nobs,
    )
    
    cost    = MetaDriveCost(nx, nu, nb, T, batch_size, vref, device, dtype)
    dynamic = MetaDriveDynamic(nx, nu, T, L, delta_t, eps, device, dtype)
    barrier = MetaDriveBarrier(nx, nu, nb, T, m, batch_size, L, W, eps, device, dtype)
    umin    = torch.tensor([-5.0, -pi/4], device=device, dtype=dtype)
    umax    = torch.tensor([ 5.0,  pi/4], device=device, dtype=dtype)
    
    # build MPC solver
    mpc     = ParallelDiffMPCBF(
        nx         = nx,
        nu         = nu,
        nb         = nb,
        T          = T,
        m          = 2,
        batch_size = batch_size,
        cost       = cost,
        dynamic    = dynamic,
        barrier    = barrier,
        umin       = umin,
        umax       = umax,
        two_order_mode = 'heading',
        dtype      = dtype,
    )
    mpc.to(device)

    # build Trainer
    trainer = Trainer(
        env = env,
        mpc = mpc,
        delta_t = delta_t,
        N = 200,
        batch_size = batch_size,
        num_epoch = 100,
        lr = 5e-4,
        loss_weight = [1.0, 1.0],
        buffer_size = 10,
        update_freq = 10,
        vref = vref,
        gamma = 0.2,
        dtype = dtype,
        device = device,
        seed = seed,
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