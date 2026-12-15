from diffmpc_cbf_cp import ParallelDiffMPCBF
from diffmpc_cbf_cp.utils import *
from diffmpc_cbf_cp.base import SQPStatus, SystemParams
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from numpy import ndarray
from .env import ParallelEnv
from metadrive.component.vehicle.vehicle_type import BaseVehicle, DefaultVehicle
from metadrive.component.navigation_module.node_network_navigation import NodeNetworkNavigation
from metadrive.component.road_network.node_road_network import NodeRoadNetwork
from metadrive.component.lane.pg_lane import PGLane
from metadrive.utils.doc_utils import generate_gif
from .system import *
from typing import List, Tuple
from datetime import datetime
import json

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
            train_log_path: str = './log/train.txt',
            tensorboard_log_path: str = './log/exp',
            eval_gif_path: str = './log/eval',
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
        self._eval_gif_path = eval_gif_path
        self._nx = mpc._nx
        self._nu = mpc._nu
        self._nb = mpc._nb
        self._nobs = self._nb-2
        self._T  = mpc._T
        self._ntau = mpc._ntau
        self._nv = mpc._nv
        self._vardim = mpc._vardim
        self._n_total = self._N * (self._T + 1)
        if buffer_size <= 0 or dybuffer_size <= 0 or buffer_size % self._bsz or dybuffer_size % buffer_size:
            raise ValueError("Buffer sizes count samples. Align them with batch and update boundaries.")
        self._normalizer = dybuffer_size * (self._T + 1)

        
        self._writer = SummaryWriter(log_dir=tensorboard_log_path)
        self._envseed_sampler = EnvSeedSampler(self._train_start_seed, self._num_scens)
        self._envseed_test = [self._test_start_seed+i for i in range(self._num_scens_test)]

    def train(self):
        self._mpc.train()
        _cw = self._mpc._ones(self._T+1); _cw[-1] = 10.0
        lsply: float = 0.0
        lsdym: float = 0.0
        w1, w2 = self._loss_weight

        self._write_log('Start to Training! 😄')
        # set optim
        optimizer_ply = torch.optim.Adam(list(self._mpc._cost.parameters()) + list(self._mpc._barrier.parameters()), lr=self._lr)
        optimizer_dym = torch.optim.Adam(list(self._mpc._dynamic.parameters()), lr=self._lr)
        optimizer_ply.zero_grad()
        optimizer_dym.zero_grad()

        valid_ls: List[Tensor] = []
        x_ls: List[Tensor]      = []
        b_ls: List[Tensor]      = []
        pref_ls: List[Tensor]   = []
        psiref_ls: List[Tensor] = []
        u_ls: List[Tensor]      = []
        x_curr_ls: List[Tensor] = []
        x_next_ls: List[Tensor] = []

        # Collect Data
        self._mpc.reset()
        seeds = self._envseed_sampler.sample(N=self._env.num)
        self._write_log(f"Training seeds {seeds}", mode="a")
        self._env.reset_async(seeds)
        ids, obses, _, _, _, info = self._env.recv_step(self._bsz)
        buffer_nums: int = 0
        dybuffer_nums: int = 0
        update_nums: int = 0

        for k in range(self._N):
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
            x_next = self._mpc._tensor(ego_states) # (b, nx)
            
            dones = (terminateds | truncateds).flatten()
            done_ids = ids[dones]
            if len(done_ids):
                self._mpc.reset(done_ids)
                # for dones
                seeds = self._envseed_sampler.sample(N=len(done_ids))
                self._write_log(f"Reset at {k+1}, ids {done_ids.tolist()}, seeds {seeds}", mode="a")
                self._env.reset_async(seeds, done_ids)
                ids, obses, _, _, _, info = self._env.recv_step()

            # push data into buffer
            # policy need
            valid_ls.append(sqp_status == SQPStatus.CONVERGED.value)
            x_ls.append(zeta_full[..., :self._nx]) # (b, T+1, nx)
            b_ls.append(self._mpc._barrier.forward(zeta_full[..., :self._nx], self._mpc.tcon(params['barrier'], 'full'))) # (b, T+1, nb)
            pref_ls.append(prefs) # (b, T+1, 2)
            psiref_ls.append(psirefs) # (b, T+1, 1)
            # dynamic need
            u_ls.append(u_envs) # (b, nx)
            x_curr_ls.append(x_curr.detach()) # (b, nx)
            x_next_ls.append(x_next.detach()) # (b, nx)
            buffer_nums += 1
            dybuffer_nums += 1

            if buffer_nums * self._bsz >= self._buffer_size:
                x_ts = torch.concat(x_ls, dim=0) # (bt, T+1, nx)
                b_ts = torch.concat(b_ls, dim=0) # (bt, T+1, nb)
                pref_ts = torch.concat(pref_ls, dim=0) # (bt, T+1, 2)
                psiref_ts = torch.concat(psiref_ls, dim=0) # (bt, T+1, 1)

                # policy backward
                es, en, epsi = self._get_lateral_error(x_ts, pref_ts, psiref_ts)
                obj_sums = (_cw.view(1, self._T+1, 1) * (
                    es.square() + en.square() + epsi.square() + (x_ts[..., 3: 4] - self._vref).square()
                )) # (bf, T+1, 1)
                safe_sums = (torch.nn.functional.relu(-b_ts)).square() # (bf, T+1, nb)
                valid = torch.cat(valid_ls)
                policy_sums = w1 * obj_sums[valid].sum() + w2 * safe_sums[valid].sum()
                loss_policy_partial = policy_sums / self._normalizer
                if valid.any() and loss_policy_partial.requires_grad:
                    loss_policy_partial.backward()
                valid_ls.clear()
                optimizer_dym.zero_grad()

                lsply += loss_policy_partial.item()
                buffer_nums = 0
                # release memory
                x_ls.clear(); b_ls.clear(); pref_ls.clear(); psiref_ls.clear() # delete other graphs
                del es, en, epsi, obj_sums, safe_sums, policy_sums, loss_policy_partial, x_ts, b_ts, pref_ts, psiref_ts, zeta, zeta_full, pad

            if dybuffer_nums * self._bsz >= self._dybuffer_size:
                # dynamic backward
                u_ts = torch.concat(u_ls, dim=0) # (ut, nu)
                x_curr_ts = torch.concat(x_curr_ls, dim=0) # (ut, nx)
                x_next_ts = torch.concat(x_next_ls, dim=0) # (ut, nx)
                _taus = torch.concat([x_curr_ts, u_ts], dim=-1).unsqueeze(1) # (ut, 1, ntau)
                
                # predict
                dyhid = self._mpc._dynamic._get_hidden(_taus[..., :self._nx], self._mpc._tcon(params['dynamic'])[0])
                params.insert('dynamic', 'hid', dyhid, 0)
                x_preds: Tensor = self._mpc._dynamic.forward(_taus, self._mpc._tcon(params['dynamic'], 0)) # (ut, ntau) 
                x_deltas = x_preds.squeeze(1) - x_next_ts # (ut, nx)
                yaw = x_deltas[:, 2:3]
                x_deltas = torch.cat((x_deltas[:, :2], torch.atan2(yaw.sin(), yaw.cos()), x_deltas[:, 3:]), dim=1)

                loss_dynamic = x_deltas.square().mean()
                loss_dynamic.backward()
                lsdym = loss_dynamic.item()
                optimizer_ply.step(); optimizer_ply.zero_grad()
                optimizer_dym.step(); optimizer_dym.zero_grad()

                self._write_log(f'Progress {k+1}, policy: {lsply:4f}, dynamic: {lsdym:4f}', mode='a')
                lsply = 0.0; lsdym = 0.0
                u_ls.clear(); x_curr_ls.clear(); x_next_ls.clear()
                del u_ts, x_curr_ts, x_next_ts, _taus, x_preds, loss_dynamic
                dybuffer_nums = 0
                update_nums += 1
                
                if update_nums % 10 == 0:
                # if True:
                    lsply_el, lsdym_el = self.eval()
                    self._write_log(f'Evaluate {update_nums}, policy: {lsply_el:4f}, dynamic: {lsdym_el:4f}', mode='a')
                    self._writer.add_scalars('loss', {'policy': lsply_el, 'dynamic': lsdym_el}, update_nums)
            
            # print(f'{k+1} finished. status: {sqp_status}')

    def eval(self) -> Tuple[float, float]:
        self._mpc_eval.eval()
        try:
            with torch.no_grad():
                return self._eval()
        finally:
            self._mpc.train()

    def _eval(self) -> Tuple[float, float]:
        _bsz: int = 1
        _cw = self._mpc_eval._ones(self._T+1); _cw[-1] = 10.0
        w1, w2 = self._loss_weight

        x_ls: List[Tensor]      = []
        b_ls: List[Tensor]      = []
        pref_ls: List[Tensor]   = []
        psiref_ls: List[Tensor] = []
        u_ls: List[Tensor]      = []
        x_curr_ls: List[Tensor] = []
        x_next_ls: List[Tensor] = []

        reports = []
        for seed in self._envseed_test:
            start = len(x_ls)
            episode_return = 0.
            status = []
            print(f'start {seed}.')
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
                
                episode_return += rewards.item()
                status.append(sqp_status.item())
                # get ego next state
                self._env_eval.get_ego_state_async()
                ego_states = self._env_eval.recv_egostate() # (b, nx)
                x_next = self._mpc_eval._tensor(ego_states) # (b, nx)

                x_ls.append(zeta_full[..., :self._nx]) # (b, T+1, nx)
                b_ls.append(self._mpc_eval._barrier.forward(zeta_full[..., :self._nx], self._mpc_eval.tcon(params['barrier'], 'full'))) # (b, T+1, nb)
                pref_ls.append(prefs) # (b, T+1, 2)
                psiref_ls.append(psirefs) # (b, T+1, 1)
                # dynamic need
                u_ls.append(u_envs) # (b, nx)
                x_curr_ls.append(x_curr.detach()) # (b, nx)
                x_next_ls.append(x_next.detach()) # (b, nx)
                if (terminateds | truncateds).item(): break
            reports.append(dict(seed=seed, start=start, stop=len(x_ls), steps=len(status),
                                reward=episode_return, sqp_failed=sum(i != SQPStatus.CONVERGED.value for i in status),
                                terminated=bool(terminateds.item()), truncated=bool(truncateds.item()),
                                crash=bool(info[0].get('crash_vehicle')), out=bool(info[0].get('out_of_road')),
                                success=bool(info[0].get('arrive_dest'))))

        x_ts = torch.concat(x_ls, dim=0) # (bt, T+1, nx)
        b_ts = torch.concat(b_ls, dim=0) # (bt, T+1, nb)
        pref_ts = torch.concat(pref_ls, dim=0) # (bt, T+1, 2)
        psiref_ts = torch.concat(psiref_ls, dim=0) # (bt, T+1, 1)
        u_ts = torch.concat(u_ls, dim=0) # (ut, nu)
        x_curr_ts = torch.concat(x_curr_ls, dim=0) # (ut, nx)
        x_next_ts = torch.concat(x_next_ls, dim=0) # (ut, nx)
        _taus = torch.concat([x_curr_ts, u_ts], dim=-1).unsqueeze(1) # (ut, 1, ntau)

        # compute policy
        es, en, epsi = self._get_lateral_error(x_ts, pref_ts, psiref_ts)
        obj_sums = (_cw.view(1, self._T+1, 1) * (
            es.square() + en.square() + epsi.square() + (x_ts[..., 3: 4] - self._vref).square()
        )) # (bf, T+1, 1)
        safe_sums = (torch.nn.functional.relu(-b_ts)).square() # (bf, T+1, nb)
        # Report all solutions. Keep a separate SQP failure count.
        predicted = (w1 * obj_sums.squeeze(-1) + w2 * safe_sums.sum(-1)).mean(1)
        _, actual_en, actual_yaw = self._get_lateral_error(x_curr_ts[:, None], pref_ts[:, :1], psiref_ts[:, :1])
        def rms(values):
            return values.square().mean().sqrt().item()

        # compute dynamic
        dyhid = self._mpc_eval._dynamic._get_hidden(_taus[..., :self._nx], self._mpc_eval._tcon(params['dynamic'])[0])
        params.insert('dynamic', 'hid', dyhid, 0)
        x_preds: Tensor = self._mpc_eval._dynamic.forward(_taus, self._mpc_eval._tcon(params['dynamic'], 0)) # (ut, ntau) 
        x_deltas = x_preds.squeeze(1) - x_next_ts # (ut, nx)
        yaw = x_deltas[:, 2:3]
        x_deltas = torch.cat((x_deltas[:, :2], torch.atan2(yaw.sin(), yaw.cos()), x_deltas[:, 3:]), dim=1)
        for row in reports:
            window = slice(row.pop('start'), row.pop('stop'))
            row.update(predicted=predicted[window].mean().item(), dynamics=x_deltas[window].square().mean().item(),
                       lateral_rmse=rms(actual_en[window]), yaw_rmse=rms(actual_yaw[window]),
                       speed_rmse=rms(x_curr_ts[window, 3] - self._vref))
            self._write_log("EvalScenario " + json.dumps(row), mode="a")
        return tuple(float(np.mean([r[key] for r in reports])) for key in ('predicted', 'dynamics'))
    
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
