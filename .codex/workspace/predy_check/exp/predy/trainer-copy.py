# from diffmpc_cbf import ParallelDiffMPCBF
from diffmpc_cbf_cp import DmcfAdad
from diffmpc_cbf_cp.utils import *
from diffmpc_cbf_cp.base import SQPStatus, SystemParams
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from numpy import ndarray
from ..env import ParallelEnv
from metadrive.component.vehicle.vehicle_type import BaseVehicle, DefaultVehicle
from metadrive.component.navigation_module.node_network_navigation import NodeNetworkNavigation
from metadrive.component.road_network.node_road_network import NodeRoadNetwork
from metadrive.component.lane.pg_lane import PGLane
from metadrive.utils.doc_utils import generate_gif
from ..system import *
from typing import List, Tuple
from datetime import datetime
import os
import shutil
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from math import sqrt, ceil, floor

XLABEL = ['px', 'py', 'psi', 'v', 'vy', 'r', 'dltpr']
ULABEL = ['a', 'dlt']

class DyPreTrainer:
    def __init__(
            self,
            env: ParallelEnv,
            mpc: DmcfAdad,
            # basic params
            delta_t: float,
            N: int,
            batch_size: int,
            num_epoch: int,
            lr: float,
            loss_weight: List[float],
            buffer_size: int,
            dybuffer_size: int,
            vref: float,
            aref: float,
            gamma: float,
            eval_nums: int,
            # seed config
            train_start_seed: int,
            num_scens: int,
            test_start_seed: int,
            num_scens_test: int,
            # utils
            dtype: torch.dtype,
            device: torch.device,
            root_path: str = './log/dy-ctbr-mle',
            train_log_path: str = 'train.txt',
            tensorboard_log_path: str = 'exp',
            checkpoint_path: str = 'ckpt',
        ):
        self._env = env
        self._mpc = mpc
        self._delta_t = delta_t

        # train params
        self._N = N
        self._bsz = batch_size
        self._num_epoch = num_epoch
        self._lr = lr
        self._loss_weight = loss_weight
        self._buffer_size = buffer_size
        self._dybuffer_size = dybuffer_size
        self._vref = vref
        self._aref = aref
        self._gamma = gamma
        self._eval_nums = eval_nums

        # seed config
        self._train_start_seed = train_start_seed
        self._num_scens = num_scens
        self._test_start_seed = test_start_seed
        self._num_scens_test = num_scens_test

        # utils
        self._dtype = dtype
        self._device = device

        self._root_path = root_path
        if not os.path.exists(root_path): os.makedirs(root_path)
        self._train_log_path = os.path.join(root_path, train_log_path)
        self._ckpt_path = os.path.join(root_path, checkpoint_path)
        tensorboard_log_path = os.path.join(root_path, tensorboard_log_path)
        if os.path.exists(self._ckpt_path): shutil.rmtree(self._ckpt_path)
        if os.path.exists(tensorboard_log_path): shutil.rmtree(tensorboard_log_path)
        os.mkdir(self._ckpt_path)

        self._nx = mpc._nx
        self._nu = mpc._nu
        self._nb = mpc._nb
        self._nobs = self._nb-2
        self._T  = mpc._T
        self._ntau = mpc._ntau
        self._nv = mpc._nv
        self._vardim = mpc._vardim
        self._n_total = self._N * (self._T + 1)
        self._normalizer = dybuffer_size * (self._T + 1)

        self._writer = SummaryWriter(log_dir=tensorboard_log_path)
        self._labels = [f'vec{i}' for i in range(self._nobs)] + ['left', 'right']
        # frozen cost & barrier
        self._mpc._cost.requires_grad_(False)
        self._mpc._cost.eval()
        self._mpc._barrier.requires_grad_(False)
        self._mpc._barrier.eval()

    def train(self):
        self._mpc.train()
        
        # set optim
        optimizer = torch.optim.Adam(self._mpc._dynamic.parameters(), lr=self._lr)
        optimizer.zero_grad()
        with torch.no_grad(): envs, x, y = self._collect_data()

        fig, axs = self._init_figure()
        self._add_trajector(y, envs, 'true', axs=axs)
        for epoch in tqdm(range(self._num_epoch)):
            optimizer.zero_grad()
            params = ({'hid': self._mpc._dynamic._get_hidden(x[:, 0], None)}, {'hid': 0})
            y_pred: Tensor = self._mpc._dynamic.forward(x, params)[:, 0, :] # (N, T, nx)
            err = y - y_pred # (N, nx)
            err = torch.cat([
                err[:, 0:2],
                torch.atan2(torch.sin(err[:, 2:3]), torch.cos(err[:, 2:3])),
                err[:, 3:6],
            ], dim=-1) # (N, nx-1)
            scale = err.new_tensor([1.0, 1.0, 0.2, 1.0, 0.5, 0.5])
            loss = (err / scale).square().mean() # (N, nx-1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._mpc._dynamic.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()

            if (epoch+1) % 50 == 0:
                self._add_trajector(y_pred, envs, f'pred-{epoch}', axs=axs)
            
            self._writer.add_scalars('train/loss', {'loss': loss.item()}, epoch)
        self.save_ckpt(epoch-1, path='pretrain_latest.pt')

        for ax in axs: ax.legend()
        fig.savefig(os.path.join(self._root_path, 'traj-change.png'))
    

    def _init_figure(self) -> Tuple[Figure, List[Axes]]:
        fig, ax = plt.subplots(figsize=(20, 20))
        ax.set_frame_on(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel('px')
        ax.set_ylabel('py')

        axs: List[Axes] = []
        q = sqrt(self._bsz)
        w, h = ceil(q), floor(q)

        for i in range(self._bsz):
            axi = fig.add_subplot(w, h, i+1)
            axi.set_title(f'env{i}')
            axs.append(axi)

        return fig, axs
    
    def _add_trajector(self, y: Tensor, envs: Tensor, prefix: str, axs: List[Axes]):
        for i in range(self._bsz):
            _y = y[(envs == i).flatten()].detach().cpu().numpy()
            axs[i].plot(_y[:, 0], _y[:, 1], marker='.', label=f'{prefix}')
    
    def save_ckpt(self, epoch: int, optimizer: Optional[torch.optim.Optimizer]=None, metrics: Optional[Dict]=None, eval_loss: Optional[float]=None, path: str = 'ckpt.pt'):
        ckpt = {
            'epoch': epoch,
            'state_dict': self._mpc.state_dict(),
            'optimizer': None if optimizer is None else optimizer.state_dict(),
            'metrics': metrics,
            'eval_loss': eval_loss,
        }
        torch.save(ckpt, os.path.join(self._ckpt_path, path))

    def _current_hocbf(self, br: Tensor, gamma: Tensor) -> Tuple[ndarray, ndarray]:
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

    def _get_lateral_error(self, xs: Tensor, prefs: Tensor, psirefs: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        '''
        Argument:
            - xs (N, b, T+1, nx)
            - pref (N, b, T+1, 2)
            - psiref (N, b, T+1, 1)
        Returns:
            - es (N, b, T+1, 1)
            - en (N, b, T+1, 1)
            - epsi (N, b, T+1, 1)
        '''
        psi = xs[..., 2: 3] # (N, b, T+1, 1)
        c, s = torch.cos(psirefs), torch.sin(psirefs)
        p_delta = xs[..., 0: 2] - prefs # (N, b, T+1, 2)
        es = c * p_delta[..., 0: 1] + s * p_delta[..., 1: 2] # (N, b, T+1, 1)
        en = -s * p_delta[..., 0: 1] + c * p_delta[..., 1: 2] # (N, b, T+1, 1)
        epsi = torch.atan2(torch.sin(psi - psirefs), torch.cos(psi - psirefs)) # (N, b, T+1, 1)
        return es, en, epsi

    def _np2ts(self, *n: ndarray) -> List[Tensor]:
        return [self._mpc._tensor(ni) for ni in n]
    
    @property
    def _timenow(self) -> str: return datetime.now().strftime('%H:%M:%S')

    def _write_log(self, s: str, mode: str='w') -> str:
        '''
        Arguments:
            - mode: options, ['w', 'a']
        '''
        log_string: str = f'[{self._timenow}] {s}\n'
        with open(self._train_log_path, mode=mode, encoding='utf-8') as file:
            file.write(log_string)
        return log_string
