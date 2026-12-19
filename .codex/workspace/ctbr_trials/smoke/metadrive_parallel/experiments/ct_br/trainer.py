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
import json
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
        os.makedirs(self._ckpt_path, exist_ok=True)
        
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
        self._envseed_sampler = EnvSeedSampler(self._train_start_seed, self._num_scens)
        self._envseed_test = [self._test_start_seed+i for i in range(self._num_scens_test)]

        # frozen dynamic
        self._mpc._dynamic.requires_grad_(False)
        self._mpc._dynamic.eval()

    def train(self):
        self._mpc.train()
        self._mpc._dynamic.eval()
        _cw = self._mpc._ones(self._T+1); _cw[-1] = 10.0
        lsply: float = 0.0
        lsdym: float = 0.0
        w1, w2 = self._loss_weight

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
        self._write_log(f"Initial seeds {seeds}", mode="a")
        self._env.reset_async(seeds)
        ids, obses, _, _, _, info = self._env.recv_step(self._bsz)
        buffer_nums: int = 0
        dybuffer_nums: int = 0
        update_nums: int = 0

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
                self._write_log(f"Reset {k}, ids {done_ids.tolist()}, seeds {seeds}", mode="a")
                self._env.reset_async(seeds, done_ids)
                ids, obses, _, _, _, info = self._env.recv_step()

            # push data into buffer
            # policy need
            valid_ls.append(sqp_status == SQPStatus.CONVERGED.value)
            x_ls.append(zeta_full[..., :self._nx]) # (b, T+1, nx)
            b_ls.append(self._mpc._barrier.forward(zeta_full[..., :self._nx], self._mpc.tcon(params['barrier'], 'full'))) # (b, T+1, nb)
            pref_ls.append(prefs) # (b, T+1, 2)
            psiref_ls.append(psirefs) # (b, T+1, 1)
            buffer_nums += 1
            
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
                loss_policy = w1 * obj_sums[valid].sum() + w2 * safe_sums[valid].sum(dim=-1).sum()
                optimizer.zero_grad()
                if valid.any() and loss_policy.requires_grad:
                    loss_policy.backward()
                    optimizer.step()
                valid_n = int(valid.sum())
                mean_loss = loss_policy.item() / (valid_n * (self._T + 1)) if valid_n else None
                self._write_log(f'Train {k}, valid={valid_n}/{valid.numel()}, mean_policy={mean_loss}', mode='a')

                # release memory
                buffer_nums = 0
                update_nums += 1
                x_ls.clear(); b_ls.clear(); pref_ls.clear(); psiref_ls.clear(); valid_ls.clear() # delete other graphs
                del es, en, epsi, obj_sums, safe_sums, loss_policy, x_ts, b_ts, pref_ts, psiref_ts, zeta, zeta_full, pad
                
                if update_nums % 10 == 0 or k + 1 + self._buffer_size // self._bsz > self._N:
                    lsply_el = self.eval(update_nums)
                    self.save_ckpt(update_nums)
                    self._write_log(f'Evaluate {update_nums}, policy: {lsply_el:4f}', mode='a')
                    self._writer.add_scalars('loss', {'policy': lsply_el}, update_nums)
            

    def eval(self, update: int = 0) -> float:
        self._mpc_eval.eval()
        try:
            with torch.no_grad():
                return self._eval(update)
        finally:
            self._mpc.train()
            self._mpc._dynamic.eval()

    def _eval(self, update: int) -> float:
        _bsz: int = 1
        _cw = self._mpc_eval._ones(self._T+1); _cw[-1] = 10.0
        w1, w2 = self._loss_weight

        x_ls: List[Tensor]      = []
        b_ls: List[Tensor]      = []
        pref_ls: List[Tensor]   = []
        psiref_ls: List[Tensor] = []

        reports = []
        for seed in self._envseed_test:
            start = len(x_ls)
            episode_return = 0.
            failures = 0
            vehicle_slack = []
            measured = []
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

                measured.append(x_curr)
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
                failures += int(sqp_status.item() != SQPStatus.CONVERGED.value)
                vehicle_slack.append(zeta_full[:, :self._mpc_eval._Tm, self._ntau:self._ntau+self._nobs].amax())

                x_ls.append(zeta_full[..., :self._nx]) # (b, T+1, nx)
                b_ls.append(self._mpc_eval._barrier.forward(zeta_full[..., :self._nx], self._mpc_eval.tcon(params['barrier'], 'full'))) # (b, T+1, nb)
                pref_ls.append(prefs) # (b, T+1, 2)
                psiref_ls.append(psirefs) # (b, T+1, 1)
                if (terminateds | truncateds).item():
                    break
            last = info[0]
            actual = torch.cat(measured)[:, None, :]
            pf = torch.cat(pref_ls[start:])[:, :1]
            yaw = torch.cat(psiref_ls[start:])[:, :1]
            _, lat, _ = self._get_lateral_error(actual, pf, yaw)
            reports.append(dict(clean=bool(last["arrive_dest"] and not last["out_of_road"] and not last["crash"]),
                                yellow=last["yellow"], white=last["white"], on_lane=last["on_lane"], sidewalk=last["sidewalk"],
                                lateral_rmse=lat.square().mean().sqrt().item(), mean_speed=actual[..., 3].mean().item(),
                                seed=seed, update=update, start=start, steps=k+1,
                                timeout=bool(truncateds.item()),
                                capped=not bool((terminateds | truncateds).item()),
                                success=bool(last["arrive_dest"]), crash=bool(last["crash"]), crash_vehicle=bool(last["crash_vehicle"]),
                                out=bool(last["out_of_road"]), completion=float(last["route_completion"]),
                                reward=episode_return, sqp_failed=failures,
                                slack_steps=int((torch.stack(vehicle_slack) > 1e-4).sum())))

        x_ts = torch.concat(x_ls, dim=0) # (bt, T+1, nx)
        b_ts = torch.concat(b_ls, dim=0) # (bt, T+1, nb)
        pref_ts = torch.concat(pref_ls, dim=0) # (bt, T+1, 2)
        psiref_ts = torch.concat(psiref_ls, dim=0) # (bt, T+1, 1)

        # compute policy
        es, en, epsi = self._get_lateral_error(x_ts, pref_ts, psiref_ts)
        obj_sums = (_cw.view(1, self._T+1, 1) * (
            es.square() + en.square() + epsi.square() + (x_ts[..., 3: 4] - self._vref).square()
        )) # (bf, T+1, 1)
        safe_sums = (torch.nn.functional.relu(-b_ts)).square() # (bf, T+1, nb)
        loss_policy = w1 * obj_sums.mean() + w2 * safe_sums.sum(dim=-1).mean()
        pred = w1 * obj_sums.squeeze(-1) + w2 * safe_sums.sum(-1)
        for row in reports:
            start = row.pop("start")
            segment = slice(start, start + row["steps"])
            row.update(predicted_loss=pred[segment].mean().item(),
                       vehicle_penalty=safe_sums[segment, :, :self._nobs].sum(-1).mean().item(),
                       predicted_overlap_steps=int((b_ts[segment, :, :self._nobs].amin((1, 2)) < 0).sum()))
            self._write_log("Scenario " + json.dumps(row), mode="a")
        for key in ("clean", "yellow", "lateral_rmse", "mean_speed", "success", "crash", "out", "capped", "completion", "reward", "sqp_failed"):
            self._writer.add_scalar("closed_loop/" + key, np.mean([r[key] for r in reports]), update)
        return loss_policy.item()  # keep historical, step-weighted loss for comparison

    def save_ckpt(self, update: int):
        ckpt = {
            'state_dict': self._mpc.state_dict(),
            'update': update,
        }
        torch.save(ckpt, os.path.join(self._ckpt_path, f'update_{update}.pt'))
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
