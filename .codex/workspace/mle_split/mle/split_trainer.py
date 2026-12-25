# from diffmpc_cbf_cp import ParallelDiffMPCBF
from diffmpc_cbf_cp import DmcfAdap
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
import os
import json
from tqdm import tqdm


def split_backward(cost, barrier, tracking, safety):
    """Use the same MPC solve. Route only the selected loss to each parameter set."""
    cost_params = tuple(p for p in cost.parameters() if p.requires_grad)
    barrier_params = tuple(p for p in barrier.parameters() if p.requires_grad)
    if set(cost_params).intersection(barrier_params):
        raise ValueError('Cost and barrier must not share trainable parameters')
    grad_cost = torch.autograd.grad(tracking, cost_params, retain_graph=True)
    grad_barrier = torch.autograd.grad(safety, barrier_params)
    for param, grad in zip(cost_params + barrier_params, grad_cost + grad_barrier):
        param.grad = grad


class Trainer:
    def __init__(
            self,
            env: ParallelEnv,
            mpc: DmcfAdap,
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
            train_log_path: str = './log/ct-br-mle/train.txt',
            tensorboard_log_path: str = './log/ct-br-mle/exp',
            checkpoint_path: str = './log/ct-br-mle/ckpt',
            loss_mode: str = 'joint',
            barrier_lr: Optional[float] = None,
        ):
        self._env = env
        self._mpc = mpc
        self._delta_t = delta_t

        # train params
        self._N = N
        self._bsz = batch_size
        self._num_epoch = num_epoch
        self._lr = lr
        self._barrier_lr = lr if barrier_lr is None else barrier_lr
        if loss_mode not in ('joint', 'split', 'masked', 'guarded'):
            raise ValueError(f'Unknown loss mode: {loss_mode}')
        self._loss_mode = loss_mode
        self._split = loss_mode in ('split', 'guarded')
        self._mask_reference = loss_mode in ('masked', 'guarded')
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
        run = loss_mode + '_' + datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self._ckpt_path = os.path.join(checkpoint_path, run)
        os.makedirs(self._ckpt_path, exist_ok=False)
        self._train_log_path = os.path.join(self._ckpt_path, os.path.basename(train_log_path))
        print(f'Checkpoints and logs: {self._ckpt_path}')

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

        tensorboard_log_path = os.path.join(tensorboard_log_path, run)
        self._writer = SummaryWriter(log_dir=tensorboard_log_path)
        self._labels = [f'vec{i}' for i in range(self._nobs)] + ['left', 'right']
        # frozen dynamic
        self._mpc._dynamic.requires_grad_(False)
        self._mpc._dynamic.eval()

    def train(self):
        self._mpc.train()
        self._mpc._dynamic.eval()
        _cw = self._mpc._ones(self._T+1); _cw[-1] = 10.0 # (T+1, )
        w1, w2, w3 = self._loss_weight

        self._write_log('Start to Training! 😄')
        # set optim
        optimizer = torch.optim.Adam([
            {'params': self._mpc._cost.parameters(), 'lr': self._lr},
            {'params': self._mpc._barrier.parameters(), 'lr': self._barrier_lr},
        ])
        best_score = None
        optimizer.zero_grad()
        loss_bst = float('inf')
        outcomes: List[Dict] = []

        for epoch in tqdm(range(self._num_epoch)):
            valid_ts: Tensor  = self._mpc._zeros(self._N, self._bsz).to(torch.bool) # (N, b)
            x_ts: Tensor      = self._mpc._zeros(self._N, self._bsz, self._T+1, self._nx) # (N, b, T+1, nx)
            b_ts: Tensor      = self._mpc._zeros(self._N, self._bsz, self._T+1, self._nb) # (N, b, T+1, nb)
            pref_ts: Tensor   = self._mpc._zeros(self._N, self._bsz, self._T+1, 2) # (N, b, T+1, 2)
            psiref_ts: Tensor = self._mpc._zeros(self._N, self._bsz, self._T+1, 1) # (N, b, T+1, 1)
            vref_ts: Tensor   = self._mpc._zeros(self._N, self._bsz, self._T+1, 1) # (N, b, T+1, 1)
            mask_ts: Tensor   = self._mpc._zeros(self._N, self._bsz, self._nobs) # (N, b, nh)
            steps: List[Dict] = [dict() for _ in range(self._bsz)]
            episode_lens      = self._mpc._zeros(self._bsz).to(torch.int32)
            converged_nums    = self._mpc._zeros(self._bsz).to(torch.int32)

            ref_keep = None
            if self._mask_reference:
                ref_keep = torch.ones_like(vref_ts, dtype=torch.bool)
            # Collect Data
            self._mpc.reset()
            self._env.reset_async()
            ids, obses, _, _, _, info = self._env.recv_step(self._bsz)
            status: dict = dict()
            undone_ids = None
            
            for k in tqdm(range(self._N)):
            #for k in tqdm(range(30)):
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
                ego_states = self._env.recv_egostate() # (b, nx)
                x_curr = self._mpc._tensor(ego_states) # (b, nx)

                # solve mpc
                zeta, sqp_status = self._mpc.forward(x_curr, params, env_ids=undone_ids) # (b, vd)
                pad = zeta.new_zeros(zeta.shape[0], (self._T+1) * self._nv - self._vardim)
                zeta_full = torch.concat([zeta, pad], dim=-1).view(zeta.shape[0], self._T+1, self._nv) # (b, T+1, nv)

                # interaction with parallel env
                u_envs = zeta[:, self._nx: self._ntau].detach().clone() # (b, nu)
                self._env.ctrl2act_async(u_envs, undone_ids)
                actions = self._env.recv_ctrl2act()
                self._env.step_async(actions, undone_ids)
                ids, obses, rewards, terminateds, truncateds, info = self._env.recv_step()

                # push data into buffer
                valid: Tensor = (sqp_status == SQPStatus.CONVERGED.value) # (b, )
                vids: Tensor = ids[valid.detach().cpu().numpy()] # (bv, )
                x  = zeta_full[..., :self._nx] # (b, T+1, nx)
                br = self._mpc._barrier.forward(x, self._mpc.tcon(params['barrier'], 'full')) # (b, T+1, nb)

                if ref_keep is not None:
                    # Hold the mask fixed when differentiating. Stop from the first
                    # questionable future node, regardless of later re-entry.
                    with torch.no_grad():
                        ref = torch.cat([prefs, psirefs, vrefs], dim=-1)
                        h = self._mpc._barrier(ref, self._mpc.tcon(params['barrier'], 'full'))
                        danger = (h[:, 1:, :self._nobs] < 0.5).any(-1) | (h[:, 1:, self._nobs:] < 0.2).any(-1)
                        ref_keep[k, ids, 1:, 0] = danger.cumsum(dim=1) == 0
                valid_ts[k, ids]    = valid.clone()
                x_ts[k, vids]       = x[valid].clone()
                b_ts[k, vids]       = br[valid].clone()
                pref_ts[k, vids]    = prefs[valid].clone()
                psiref_ts[k, vids]  = psirefs[valid].clone()
                vref_ts[k, vids]    = vrefs[valid].clone()
                mask_ts[k, vids]    = masks[valid].clone()
                episode_lens[ids]   += 1
                converged_nums[ids] += valid
                for i, item in zip(ids, info): steps[i] = item

                dones = (terminateds | truncateds).flatten() # (b, )
                undone_ids = ids[~dones]
                if len(undone_ids) == 0: break

            safe_arrive: int = 0
            crash: int = 0
            out: int = 0
            completion: float = 0.0

            for step in steps:
                safe_arrive += float(bool(step['arrive_dest']) and not bool(step['crash']) and not bool(step["out_of_road"]))
                crash       += float(bool(step['crash_vehicle']))
                out         += float(bool(step['out_of_road']))
                completion  += float(step['route_completion'])

            outcomes.append(dict(
                epoch       = int(epoch),
                episode_len = float(episode_lens.to(torch.float32).mean().detach().cpu().item()),
                safe_arrive = safe_arrive / len(steps),
                crash       = crash / len(steps),
                out         = out / len(steps),
                completion  = completion / len(steps),
                sqp_sr      = float((converged_nums / episode_lens).mean().detach().cpu().item()),
            ))

            # objective
            es, en, epsi = self._get_lateral_error(x_ts, pref_ts, psiref_ts)
            objs = _cw.view(1, 1, self._T+1, 1) * (es.square() + en.square() + epsi.square() + (x_ts[..., 3: 4] - vref_ts).square()) # (N, b, T+1, 1)
            raw_track = self._valid_mean(objs.mean(dim=(2, 3)), valid_ts)
            loss_track = raw_track if ref_keep is None else self._valid_mean(
                objs.masked_fill(~ref_keep, 0).mean(dim=(2, 3)), valid_ts)
            self._writer.add_scalar('train/unmasked_track', raw_track.item(), epoch)

            # safety
            bvc = b_ts[..., :self._nobs] # (N, b, T+1, nh)
            brd = b_ts[..., self._nobs:] # (N, b, T+1, 2)
            mk  = mask_ts # (N, b, nh)
            rkvc = self._step_risk(bvc, margin=0.5, mask=mk)
            rkrd = self._step_risk(brd, margin=0.2)
            loss_vc = self._get_risk_loss(rkvc, valid_ts, beta=0.7, topk=0.1)
            loss_rd = self._get_risk_loss(rkrd, valid_ts, beta=0.7, topk=0.1)
            safety = w2 * loss_vc + w3 * loss_rd
            # Keep a common reporting metric, independent of the chosen routing.
            loss_policy = w1 * raw_track + safety

            # save best weight
            lsply = loss_policy.detach().item()
            lstk = raw_track.detach().item()
            self._writer.add_scalar('train/tracking_objective', loss_track.item(), epoch)
            lsvc = loss_vc.detach().item()
            lsrd = loss_rd.detach().item()
            rkvc_mean = self._valid_mean(rkvc, valid_ts).detach().item()
            rkrd_mean = self._valid_mean(rkrd, valid_ts).detach().item()
            score = tuple(outcomes[epoch][k] for k in ('safe_arrive', 'completion', 'sqp_sr'))
            if best_score is None or score > best_score:
                best_score = score
                self.save_ckpt(epoch, optimizer, outcomes[epoch], lsply, path='best_rollout.pt')
            with torch.no_grad(), open(os.path.join(self._ckpt_path, 'scenarios.jsonl'), 'a') as f:
                for j, step in enumerate(steps):
                    count = int(episode_lens[j])
                    keep = valid_ts[:count, j]
                    row = dict(epoch=epoch, seed=self._train_start_seed+j, mode=self._loss_mode,
                               steps=count, valid=int(keep.sum()), out=bool(step['out_of_road']),
                               crash=bool(step['crash']), completion=float(step['route_completion']),
                               safe=bool(step['arrive_dest'] and not step['crash'] and not step['out_of_road']),
                               last10_invalid=int((~keep[-10:]).sum()),
                               last10_road_warnings=int(((rkrd[:count, j] > 0) & keep)[-10:].sum()))
                    f.write(json.dumps(row) + '\n')
            
            if lsply < loss_bst:
                loss_bst = lsply
                self.save_ckpt(epoch, optimizer, outcomes[epoch], lsply, path='best_training.pt')

            if (epoch + 1) % 10 == 0:
                self.save_ckpt(epoch, optimizer, outcomes[epoch], lsply, path=f'epoch_{epoch}.pt')
            
            optimizer.zero_grad(set_to_none=True)
            if self._split:
                split_backward(self._mpc._cost, self._mpc._barrier, w1 * loss_track, safety)
            else:
                (w1 * loss_track + safety).backward()
            torch.nn.utils.clip_grad_norm_(self._mpc.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            self.save_ckpt(epoch, optimizer, path='latest.pt')
            self._write_log(f'Train {epoch}, policy: {lsply:4f}, track: {lstk:4f}, veh: {lsvc:4f}, road: {lsrd:4f}', mode='a')

            self._writer.add_scalars('train/loss', {'policy': lsply, 'track': lstk, 'veh': lsvc, 'road': lsrd}, epoch)
            self._writer.add_scalars('train/risk', {'veh_mean': rkvc_mean, 'rd_mean': rkrd_mean}, epoch)
            self._writer.add_scalars('train/episode_len', {'episode_len': outcomes[epoch]['episode_len']}, epoch)
            self._writer.add_scalars('train/safe_arrive', {'safe_arrive': outcomes[epoch]['safe_arrive']}, epoch)
            self._writer.add_scalars('train/crash', {'crash': outcomes[epoch]['crash']}, epoch)
            self._writer.add_scalars('train/out', {'out': outcomes[epoch]['out']}, epoch)
            self._writer.add_scalars('train/completion', {'completion': outcomes[epoch]['completion']}, epoch)
            self._writer.add_scalars('train/sqp_sr', {'sqp_sr': outcomes[epoch]['sqp_sr']}, epoch)
        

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
    
    def _step_risk(self, br: Tensor, margin: float, mask: Optional[Tensor]=None) -> Tensor:
        '''
        Arguments:
            - br (N, b, T+1, nh)
            - mask (N, b, nh)
        '''
        risk = torch.relu(margin - br).square() # (N, b, T+1, nh)
        if mask is not None:
            risk = risk * mask.unsqueeze(2)
        return risk[:, :, 1:].amax(dim=(2, 3))  # (N, b)

    def _valid_mean(self, values: Tensor, valid: Tensor) -> Tensor:
        '''
        Arguments:
            - values (N, b)
            - valid (N, b)
        '''
        counts = valid.sum(dim=0) # (b, )
        per_env = values.masked_fill(~valid, 0).sum(dim=0) / counts.clamp_min(1)
        return per_env[counts > 0].mean()

    def _get_risk_loss(self, risk_step: Tensor, valid: Tensor, beta: float=0.7, topk: float = 0.1) -> Tensor:
        '''
        Arguments:
            - risk_step (N, b)
            - valid (N, b)
        '''
        losses = []
        for risk, keep in zip(risk_step.T, valid.T):
            values = risk[keep]
            if values.numel():
                k = max(1, math.ceil(topk * values.numel()))
                losses.append((1 - beta) * values.mean() + beta * values.topk(k).values.mean())
        
        if not losses:
            raise ValueError('No valid SQP steps')
        return torch.stack(losses).mean()
    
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
