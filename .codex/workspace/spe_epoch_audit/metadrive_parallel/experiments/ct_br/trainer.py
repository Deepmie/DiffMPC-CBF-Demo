from diffmpc_cbf_cp import ParallelDiffMPCBF
from diffmpc_cbf_cp.utils import *
from diffmpc_cbf_cp.base import SQPStatus, SystemParams
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from numpy import ndarray
from ...env import ParallelEnv
from metadrive.component.vehicle.vehicle_type import BaseVehicle, DefaultVehicle
from metadrive.component.navigation_module.node_network_navigation import NodeNetworkNavigation
from metadrive.component.road_network.node_road_network import NodeRoadNetwork
from metadrive.component.lane.pg_lane import PGLane
from metadrive.utils.doc_utils import generate_gif
from ...system import *
from typing import List, Tuple
from datetime import datetime
import os
import shutil
from tqdm import tqdm

class EnvSeedSampler:
    def __init__(self, start_seed: int, size: int):
        self._start_seed = start_seed
        self._end_seed = start_seed + size

    def sample(self, N: int) -> List[int]:
        return np.random.randint(self._start_seed, self._end_seed, size=N).tolist()

class Trainer:
    def __init__(
            self,
            env: ParallelEnv,
            env_eval: ParallelEnv,
            mpc: ParallelDiffMPCBF,
            mpc_eval: ParallelDiffMPCBF,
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
            train_log_path: str = './log/ct-br/train.txt',
            tensorboard_log_path: str = './log/ct-br/exp',
            checkpoint_path: str = './log/ct-br/ckpt',
        ):
        self._env = env
        self._env_eval = env_eval
        self._mpc = mpc
        self._mpc_eval = mpc_eval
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
        self._train_log_path = train_log_path
        self._ckpt_path = checkpoint_path
        if not os.path.exists(self._ckpt_path): os.mkdir(self._ckpt_path)
        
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

        if os.path.exists(tensorboard_log_path):
            shutil.rmtree(tensorboard_log_path)
        
        self._writer = SummaryWriter(log_dir=tensorboard_log_path)
        self._envseed_sampler = EnvSeedSampler(self._train_start_seed, self._num_scens)
        self._envseed_test = [self._test_start_seed+i for i in range(self._num_scens_test)]

        # frozen dynamic
        self._mpc._dynamic.requires_grad_(False)
        self._mpc._dynamic.eval()

    def train(self):
        self._mpc.train()
        _cw = self._mpc._ones(self._T+1); _cw[-1] = 10.0
        w1, w2, w3 = self._loss_weight

        self._write_log('Start to Training! 😄')
        # set optim
        optimizer = torch.optim.Adam(list(self._mpc._cost.parameters()) + list(self._mpc._barrier.parameters()), lr=self._lr)
        optimizer.zero_grad()

        valid_ls: List[Tensor] = []
        x_ls: List[Tensor]      = []
        b_ls: List[Tensor]      = []
        pref_ls: List[Tensor]   = []
        psiref_ls: List[Tensor] = []

        # Collect Data
        self._mpc.reset()
        seeds = self._envseed_sampler.sample(N=self._env.num)
        self._env.reset_async(seeds)
        ids, obses, _, _, _, info = self._env.recv_step(self._bsz)
        buffer_nums: int = 0
        update_nums: int = 0
        status: dict = dict()

        for k in tqdm(range(self._N)):
            # get transitor data
            self._env.get_transitor_data_async()
            prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = self._env.recv_transitor()
            prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = self._np2ts(prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks)

            pctn = {
                'cost': {'pref': (prefs, 0), 'psiref': (psirefs, 0), 'vref': (self._vref, None)},
                'barrier': {
                    'pvc': (poses, 0), 'psivc': (headings, 0), 'lenvc': (lengths, 0), 'widvc': (widths, 0), 'maskvc': (masks, 0), 'gamma': (self._gamma, None),
                    'pref': (prefs, 0), 'psiref': (psirefs, 0), 'nleft': (nlefts, 0), 'nright': (nrights, 0),
                },
            }
            params = SystemParams(pctn)

            # get ego curr state
            self._env.get_ego_state_async()
            ego_states = self._env.recv_egostate() # (b, nx)
            x_curr = self._mpc._tensor(ego_states) # (b, nx)

            # solve mpc
            zeta, sqp_status = self._mpc.forward(x_curr, params) # (b, vd)
            pad = zeta.new_zeros(self._bsz, (self._T+1) * self._nv - self._vardim)
            zeta_full = torch.concat([zeta, pad], dim=-1).view(self._bsz, self._T+1, self._nv) # (b, T+1, nv)

            # interaction with parallel env
            u_envs = zeta[:, self._nx: self._ntau].detach().clone() # (b, nu)
            self._env.ctrl2act_async(u_envs)
            actions = self._env.recv_ctrl2act()
            self._env.step_async(actions)
            ids, obses, rewards, terminateds, truncateds, info = self._env.recv_step()

            # get ego next state
            self._env.get_ego_state_async()
            ego_states = self._env.recv_egostate() # (b, nx)
            # x_next = self._mpc._tensor(ego_states) # (b, nx)
            
            dones = (terminateds | truncateds).flatten()
            done_ids = ids[dones]
            if len(done_ids):
                self._mpc.reset(done_ids)
                # for dones
                seeds = self._envseed_sampler.sample(N=len(done_ids))
                self._env.reset_async(seeds, done_ids)
                ids, obses, _, _, _, info = self._env.recv_step()

            # push data into buffer
            # policy need
            valid_ls.append(sqp_status == SQPStatus.CONVERGED.value)
            x_ls.append(zeta_full[..., :self._nx]) # (b, T+1, nx)
            b_ls.append(self._mpc._barrier.forward(zeta_full[..., :self._nx], self._mpc.tcon(params['barrier'], 'full'))) # (b, T+1, nb)
            pref_ls.append(prefs) # (b, T+1, 2)
            psiref_ls.append(psirefs) # (b, T+1, 1)

            for sts in sqp_status.detach().cpu().numpy().tolist():
                name = SQPStatus(sts).name
                if name not in status:
                    status[name] = 1
                else:
                    status[name] += 1

            buffer_nums += 1
            
            if buffer_nums * self._bsz >= self._buffer_size:
                x_ts = torch.concat(x_ls, dim=0) # (bt, T+1, nx)
                b_ts = torch.concat(b_ls, dim=0) # (bt, T+1, nb)
                pref_ts = torch.concat(pref_ls, dim=0) # (bt, T+1, 2)
                psiref_ts = torch.concat(psiref_ls, dim=0) # (bt, T+1, 1)

                # objective
                es, en, epsi = self._get_lateral_error(x_ts, pref_ts, psiref_ts)
                obj_sums = (_cw.view(1, self._T+1, 1) * (
                    es.square() + en.square() + epsi.square() + (x_ts[..., 3: 4] - self._vref).square()
                )) # (bf, T+1, 1)

                # safety
                bvc = b_ts[..., :self._nobs]
                brd = b_ts[..., self._nobs:]
                loss_vc = torch.relu(0.5 - bvc).square()
                loss_rd = torch.relu(-brd).square()

                valid = torch.cat(valid_ls)
                loss_policy = w1 * obj_sums[valid].sum() + w2 * loss_vc[valid].sum(dim=-1).sum() + w3 * loss_rd[valid].sum(dim=-1).sum()
                optimizer.zero_grad()
                loss_policy.backward()
                optimizer.step()
                self._write_log(f'Train {k}, policy: {loss_policy:4f}', mode='a')

                # release memory
                buffer_nums = 0
                update_nums += 1
                x_ls.clear(); b_ls.clear(); pref_ls.clear(); psiref_ls.clear(); valid_ls.clear() # delete other graphs
                del es, en, epsi, obj_sums, loss_vc, loss_rd, loss_policy, x_ts, b_ts, pref_ts, psiref_ts, zeta, zeta_full, pad
                
                if (update_nums + 1) % 10 == 0:
                    lsply_el, metrics = self.eval()
                    self.save_ckpt()
                    self._write_log(f'Evaluate {update_nums}, policy: {lsply_el:4f}', mode='a')
                    self._writer.add_scalars('loss', {'policy': lsply_el}, update_nums)
                    self._writer.add_scalars('eval', metrics, update_nums)
        
        print('finished')
        print(status)
            

    def eval(self) -> Tuple[float, float]:
        self._mpc_eval.eval()
        with torch.no_grad():
            res = self._eval()
        self._mpc.train()
        return res

    def _eval(self) -> Tuple[float, float]:
        _bsz: int = 1
        _cw = self._mpc_eval._ones(self._T+1); _cw[-1] = 10.0
        w1, w2, w3 = self._loss_weight

        x_ls: List[Tensor]      = []
        b_ls: List[Tensor]      = []
        pref_ls: List[Tensor]   = []
        psiref_ls: List[Tensor] = []
        outcomes: List[Dict]    = []

        for seed in self._envseed_test:
            self._mpc_eval.reset()
            self._env_eval.reset_async([seed])
            ids, obses, _, _, _, info = self._env_eval.recv_step()

            for k in range(self._eval_nums):
                self._env_eval.get_transitor_data_async()
                prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = self._env_eval.recv_transitor()
                prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = self._np2ts(prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks)

                pctn = {
                    'cost': {'pref': (prefs, 0), 'psiref': (psirefs, 0), 'vref': (self._vref, None)},
                    'barrier': {
                        'pvc': (poses, 0), 'psivc': (headings, 0), 'lenvc': (lengths, 0), 'widvc': (widths, 0), 'maskvc': (masks, 0), 'gamma': (self._gamma, None),
                        'pref': (prefs, 0), 'psiref': (psirefs, 0), 'nleft': (nlefts, 0), 'nright': (nrights, 0),
                    },
                }
                params = SystemParams(pctn)

                # get ego curr state
                self._env_eval.get_ego_state_async()
                ego_states = self._env_eval.recv_egostate() # (b, nx)
                x_curr = self._mpc_eval._tensor(ego_states) # (b, nx)

                # solve mpc
                zeta, sqp_status = self._mpc_eval.forward(x_curr, params) # (b, vd)
                pad = zeta.new_zeros(_bsz, (self._T+1) * self._nv - self._vardim)
                zeta_full = torch.concat([zeta, pad], dim=-1).view(_bsz, self._T+1, self._nv) # (b, T+1, nv)

                # interaction with parallel env
                u_envs = zeta[:, self._nx: self._ntau].detach().clone() # (b, nu)
                self._env_eval.ctrl2act_async(u_envs)
                actions = self._env_eval.recv_ctrl2act()
                self._env_eval.step_async(actions)
                ids, obses, rewards, terminateds, truncateds, info = self._env_eval.recv_step()
                
                # get ego next state
                self._env_eval.get_ego_state_async()
                ego_states = self._env_eval.recv_egostate() # (b, nx)

                x_ls.append(zeta_full[..., :self._nx]) # (b, T+1, nx)
                b_ls.append(self._mpc_eval._barrier.forward(zeta_full[..., :self._nx], self._mpc_eval.tcon(params['barrier'], 'full'))) # (b, T+1, nb)
                pref_ls.append(prefs) # (b, T+1, 2)
                psiref_ls.append(psirefs) # (b, T+1, 1)
                if (terminateds | truncateds).item(): break

            step = info[0]
            outcomes.append(dict(
                safe_arrive = float(bool(step['arrive_dest']) and not bool(step['crash']) and not bool(step["out_of_road"])),
                crash       = float(bool(step['crash_vehicle'])),
                out         = float(bool(step['out_of_road'])),
                completion  = float(step['route_completion']),
            ))

        x_ts = torch.concat(x_ls, dim=0) # (bt, T+1, nx)
        b_ts = torch.concat(b_ls, dim=0) # (bt, T+1, nb)
        pref_ts = torch.concat(pref_ls, dim=0) # (bt, T+1, 2)
        psiref_ts = torch.concat(psiref_ls, dim=0) # (bt, T+1, 1)

        # objective
        es, en, epsi = self._get_lateral_error(x_ts, pref_ts, psiref_ts)
        obj_sums = (_cw.view(1, self._T+1, 1) * (
            es.square() + en.square() + epsi.square() + (x_ts[..., 3: 4] - self._vref).square()
        )) # (bf, T+1, 1)

        # safety
        bvc = b_ts[..., :self._nobs]
        brd = b_ts[..., self._nobs:]
        loss_vc = torch.relu(0.5 - bvc).square()
        loss_rd = torch.relu(-brd).square()
        loss_policy = w1 * obj_sums.mean() + w2 * loss_vc.sum(dim=-1).mean() + w3 * loss_rd.sum(dim=-1).mean()

        # metric
        n = len(outcomes)
        metrics = {key: sum(item[key] for item in outcomes) / n for key in outcomes[0]}
        return loss_policy.item(), metrics

    def save_ckpt(self):
        ckpt = {
            'state_dict': self._mpc.state_dict(),
        }
        torch.save(ckpt, os.path.join(self._ckpt_path, 'ckpt.pt'))
    
    def _get_lateral_error(self, xs: Tensor, prefs: Tensor, psirefs: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        '''
        Argument:
            - xs (N, T+1, nx)
            - pref (N, T+1, 2)
            - psiref (N, T+1, 1)
        Returns:
            - es (N, T+1, 1)
            - en (N, T+1, 1)
            - epsi (N, T+1, 1)
        '''
        psi = xs[..., 2: 3] # (N, T+1, 1)
        c, s = torch.cos(psirefs), torch.sin(psirefs)
        p_delta = xs[..., 0: 2] - prefs # (N, T+1, 2)
        es = c * p_delta[..., 0: 1] + s * p_delta[..., 1: 2] # (N, T+1, 1)
        en = -s * p_delta[..., 0: 1] + c * p_delta[..., 1: 2] # (N, T+1, 1)
        epsi = torch.atan2(torch.sin(psi - psirefs), torch.cos(psi - psirefs)) # (N, T+1, 1)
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
