# from diffmpc_cbf_cp import ParallelDiffMPCBF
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
from glob import glob

TRAJ_COLORS = {
    'true': '#222222',
    'pred-0': '#1f77b4',
    'pred-49': '#ff7f0e',
    'pred-99': '#2ca02c',
    'pred-149': '#d62728',
    'pred-199': '#9467bd',
}

class DyPreTrainer:
    def __init__(
            self,
            mpc: DmcfAdad,
            num_epoch: float,
            lr: float,
            batch_size: int,
            root_path: str = 'log/dy-ctbr-mle/predym',
            data_path: str = 'examples/metadrive-parallel/experiments/dy-ctbr-mle/predy/data',
            data_save_format: str = 'csv',
        ):
        self._mpc = mpc
        # train param config
        self._num_epoch = num_epoch
        self._lr = lr
        self._bsz = batch_size
        self._dtype = mpc._dtype
        self._device = mpc._device
        self._root_path = root_path
        self._data_path = data_path
        self._data_save_format = data_save_format
        self._nx = mpc._nx
        self._nu = mpc._nu
        self._T  = mpc._T

        if not os.path.exists(root_path): os.makedirs(root_path)
        self._train_log_path = os.path.join(root_path, 'train.txt')
        self._ckpt_path = os.path.join(root_path, 'ckpt')
        self._tensorboard_path = os.path.join(root_path, 'tsb')
        if os.path.exists(self._ckpt_path): shutil.rmtree(self._ckpt_path)
        if os.path.exists(self._tensorboard_path): shutil.rmtree(self._tensorboard_path)
        os.mkdir(self._ckpt_path)
        os.mkdir(self._tensorboard_path)

        self._writer = SummaryWriter(log_dir=self._tensorboard_path)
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
        env_ids, labels, xs, ys = self._get_data()

        fig, axs = self._init_figure()
        self._add_trajector(ys, env_ids, labels, 'true', axs=axs)
        # START TRAIN
        for epoch in tqdm(range(self._num_epoch)):
            optimizer.zero_grad()
            params = ({'hid': self._mpc._dynamic._get_hidden(xs, None)}, {'hid': 0})
            y_pred: Tensor = self._mpc._dynamic.forward(xs.unsqueeze(1), params)[:, 0, :] # (N, T, nx)
            err = ys - y_pred # (N, nx)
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

            if (epoch == 0) or ((epoch+1) % 50 == 0):
                self._add_trajector_predictive(xs, env_ids, labels, f'pred-{epoch}', axs=axs)
            
            self._writer.add_scalars('train/loss', {'loss': loss.item()}, epoch)
        self.save_ckpt(epoch-1, path='pretrain_latest.pt')

        for ax in axs: ax.legend()
        # fig.savefig(os.path.join(self._root_path, 'traj-change.png'))
        # fig.show()

    def _get_data(self) -> Tuple[ndarray, ndarray, Tensor, Tensor]:
        datas: List[ndarray] = []
        for dpth in glob(os.path.join(self._data_path, f'*.{self._data_save_format}')):
            datas.append(pd.read_csv(dpth).to_numpy())
        datas = np.concatenate(datas)
        env_ids, labels, xs, ys = datas[:, 0], datas[:, 1], datas[:, 2: 11], datas[:, 11: 18]
        xs, ys = self._np2ts(xs.astype(np.float64), ys.astype(np.float64))
        xs.requires_grad_(); ys.requires_grad_()
        return env_ids, labels, xs, ys

    def _init_figure(self) -> Tuple[Figure, List[Axes]]:
        fig, ax = plt.subplots(figsize=(40, 40))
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
    
    def _add_trajector(self, y: Tensor, env_ids: ndarray, labels: ndarray, prefix: str, axs: List[Axes]):
        color = TRAJ_COLORS.get(prefix)
        for i in range(self._bsz):
            _y: ndarray = y.detach().cpu().numpy()
            _y = _y[(env_ids == i) & (labels == 'IDMPolicy')]
            axs[i].plot(_y[:, 0], _y[:, 1], marker='.', color=color, label=f'{prefix}')

    def _add_trajector_predictive(self, xs: Tensor, env_ids: ndarray, labels: ndarray, prefix: str, axs: List[Axes], split_num: int=5):
        color = TRAJ_COLORS.get(prefix)
        for i in range(self._bsz):
            _xs = xs[(env_ids == i) & (labels == 'IDMPolicy')]
            N = _xs.shape[0]

            if N <= self._T:
                continue
            
            step = max(N // split_num, 1)
            steps: List[int] = [k * step for k in range(split_num) if k * step + self._T <= N]

            for j, s in enumerate(steps):
                _x = _xs[s, :self._nx].detach() # (nx, )
                _us = _xs[s: s+self._T, self._nx:] # (T, nu)
                _ys_pred = [_x.detach().cpu().numpy()]

                with torch.no_grad():
                    for t in range(self._T):
                        _tau = torch.concat([_x, _us[t]], dim=-1).unsqueeze(0) # (1, ntau)
                        params = ({'hid': self._mpc._dynamic._get_hidden(_tau, None)}, {'hid': 0})
                        y_pred: Tensor = self._mpc._dynamic.forward(_tau.unsqueeze(1), params)[0, 0, :] # (nx, )
                        _x = y_pred
                        _ys_pred.append(_x.detach().cpu().numpy())

                    _ys_pred = np.stack(_ys_pred, axis=0)
                    axs[i].plot(
                        _ys_pred[:, 0],
                        _ys_pred[:, 1],
                        marker='.',
                        color=color,
                        label=prefix if j == 0 else None,
                    )
        
    def save_ckpt(self, epoch: int, optimizer: Optional[torch.optim.Optimizer]=None, metrics: Optional[Dict]=None, eval_loss: Optional[float]=None, path: str = 'ckpt.pt'):
        ckpt = {
            'epoch': epoch,
            'state_dict': self._mpc._dynamic.state_dict(),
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
