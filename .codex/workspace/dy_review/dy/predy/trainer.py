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

    def _collect_data(self) -> Tuple[Tensor, Tensor]:
        env_ls: List[Tensor] = []
        x_ls: List[Tensor]  = []
        y_ls: List[Tensor]  = []

        # Collect Data
        self._mpc.reset()
        self._env.reset_async()
        ids, obses, _, _, _, info = self._env.recv_step(self._bsz)
        undone_ids = np.arange(0, self._bsz, dtype=np.int32)
        delta_prev = self._mpc._zeros(self._bsz, 1)
        
        for k in tqdm(range(self._N)):
            # get transitor data
            self._env.get_transitor_data_async(undone_ids)
            prefs, psirefs, nlefts, nrights, vrefs, poses, headings, lengths, widths, masks = self._env.recv_transitor()
            prefs, psirefs, nlefts, nrights, vrefs, poses, headings, lengths, widths, masks = self._np2ts(prefs, psirefs, nlefts, nrights, vrefs, poses, headings, lengths, widths, masks)

            pctn = {
                'cost': {'pref': (prefs, 0), 'psiref': (psirefs, 0), 'vref': (vrefs, 0)},
                'barrier': {
                    'pvc': (poses, 0), 'psivc': (headings, 0), 'lenvc': (lengths, 0), 'widvc': (widths, 0), 'maskvc': (masks, 0),
                    'pref': (prefs, 0), 'psiref': (psirefs, 0), 'nleft': (nlefts, 0), 'nright': (nrights, 0),
                },
            }
            params = SystemParams(pctn)

            # get ego curr state
            self._env.get_ego_state_async(undone_ids)
            ego_states = self._env.recv_egostate() # (bud, nx-1)
            x_curr = self._mpc._tensor(ego_states) # (bud, nx-1)
            x_curr = torch.concat([x_curr, delta_prev[undone_ids]], dim=-1) # (bud, nx)

            # solve mpc
            zeta, sqp_status = self._mpc.forward(x_curr, params, env_ids=undone_ids) # (bud, vd)
            pad = zeta.new_zeros(zeta.shape[0], (self._T+1) * self._nv - self._vardim)
            zeta_full = torch.concat([zeta, pad], dim=-1).view(zeta.shape[0], self._T+1, self._nv) # (bud, T+1, nv)

            # interaction with parallel env
            u_envs = zeta[:, self._nx: self._ntau].detach().clone() # (bud, nu)
            delta_prev[undone_ids] = u_envs[:, 1:2] # (bud, 1)
            self._env.ctrl2act_async(u_envs, undone_ids)
            actions = self._env.recv_ctrl2act()
            self._env.step_async(actions, undone_ids)
            ids, obses, rewards, terminateds, truncateds, info = self._env.recv_step()

            # get ego next state
            self._env.get_ego_state_async(undone_ids)
            ego_states = self._env.recv_egostate() # (bud, nx-1)
            x_next = self._mpc._tensor(ego_states) # (bud, nx-1)
            x_next = torch.concat([x_next, delta_prev[undone_ids]], dim=-1) # (bud, nx)

            # push data into buffer
            valid: Tensor = (sqp_status == SQPStatus.CONVERGED.value) # (bud, )
            idsts: Tensor = self._mpc._tensor(ids)
            env_ls.append(idsts[valid]) # (bv, )
            x_ls.append(zeta_full[valid, :self._T, :self._ntau]) # (bv, T, ntau)
            y_ls.append(x_next[valid]) # (bv, nx)

            dones = (terminateds | truncateds).flatten() # (bud, )
            undone_ids = ids[~dones]
            if len(undone_ids) == 0: break

        envts = torch.concat(env_ls, dim=0).unsqueeze(-1) # (N, 1)
        xts = torch.concat(x_ls, dim=0) # (N, T, ntau)
        yts = torch.concat(y_ls, dim=0) # (N, nx)

        # write in files
        labels = ['env_id'] + [f'{n}{t}' for t in range(self._T) for n in XLABEL+ULABEL] + [f'{n}_pred' for n in XLABEL] # (1+T*ntau+nx)
        datas = torch.concat([envts, xts.view(xts.shape[0], -1), yts], dim=-1).detach().cpu().numpy() # (N, 1+T*ntau+nx)
        df = pd.DataFrame(datas, columns=labels)
        df.to_csv(os.path.join(self._root_path, 'dynamic.csv'), index=False)
        return envts, xts, yts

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
