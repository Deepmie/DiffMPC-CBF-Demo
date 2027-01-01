# from diffmpc_cbf import ParallelDiffMPCBF
from diffmpc_cbf import DmcfAdad
from diffmpc_cbf.utils import *
from diffmpc_cbf.base import SQPStatus, SystemParams
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from numpy import ndarray
from apps.metadrive.env import ParallelEnv
from metadrive.component.vehicle.vehicle_type import BaseVehicle, DefaultVehicle
from metadrive.component.navigation_module.node_network_navigation import NodeNetworkNavigation
from metadrive.component.road_network.node_road_network import NodeRoadNetwork
from metadrive.component.lane.pg_lane import PGLane
from metadrive.utils.doc_utils import generate_gif
from system import *
from typing import List, Tuple
from datetime import datetime
import os
import shutil
from tqdm import tqdm
import pandas as pd

NOUSEID = 1001
MTSTATUS = ['arrive_dest', 'crash_vehicle', 'out_of_road', 'no_things']
XLABEL = ['px', 'py', 'psi', 'v', 'vy', 'r', 'dltpr']
ULABEL = ['a', 'dlt']
BLABEL = [f'vec{i}' for i in range(3)] + ['left', 'right']

class Trainer:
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
            vref: float,
            aref: float,
            gamma: float,
            eval_nums: int,
            # seed config
            start_seed: int,
            num_scens: int,
            # utils
            dtype: torch.dtype,
            device: torch.device,
            exp_name: Optional[str] = None,
            root_path: str = 'log/dy-ctbr-mle',
            dynamic_ckpt_path: str = 'log/dy-ctbr-mle/predym/ckpt/pretrain_latest.pt',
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
        self._vref = vref
        self._aref = aref
        self._gamma = gamma
        self._eval_nums = eval_nums
        # seed config
        self._start_seed = start_seed
        self._num_scens = num_scens
        # utils
        self._dtype = dtype
        self._device = device

        self._nx = mpc._nx
        self._nu = mpc._nu
        self._nb = mpc._nb
        self._nobs = self._nb-2
        self._T  = mpc._T
        self._ntau = mpc._ntau
        self._nv = mpc._nv
        self._vardim = mpc._vardim
        self._n_total = self._N * (self._T + 1)

        if exp_name is not None: root_path = os.path.join(root_path, exp_name)
        self._root_path = root_path
        if not os.path.exists(root_path): os.makedirs(root_path)
        self._train_log_path = os.path.join(root_path, 'train.txt')
        self._ckpt_path = os.path.join(root_path, 'ckpt')
        self._tensorboard_path = os.path.join(root_path, 'tsb')
        self._data_path = os.path.join(root_path, 'data')
        if os.path.exists(self._ckpt_path): shutil.rmtree(self._ckpt_path)
        if os.path.exists(self._tensorboard_path): shutil.rmtree(self._tensorboard_path)
        if os.path.exists(self._data_path): shutil.rmtree(self._data_path)
        os.mkdir(self._ckpt_path)
        os.mkdir(self._tensorboard_path)
        os.mkdir(self._data_path)

        self._writer = SummaryWriter(log_dir=self._tensorboard_path)
        
        # frozen dynamic
        self._mpc._dynamic.requires_grad_(False)
        self._mpc._dynamic.eval()
        ckpt = torch.load(dynamic_ckpt_path)
        self._mpc._dynamic.load_state_dict(ckpt['state_dict'])

    def train(self):
        self._mpc.train()
        self._mpc._dynamic.eval()
        _cw = self._mpc._ones(self._T+1); _cw[-1] = 10.0 # (T+1, )
        w1, w2, w3 = self._loss_weight

        self._write_log('Start to Training! 😄')
        # set optim
        optimct = torch.optim.Adam(self._mpc._cost.parameters(), lr=self._lr)
        optimbr = torch.optim.Adam(self._mpc._barrier.parameters(), lr=self._lr)
        optimct.zero_grad()
        optimbr.zero_grad()
        loss_bst = float('inf')
        outcomes: List[Dict] = []

        for epoch in tqdm(range(self._num_epoch)):
            env_id_ts: Tensor = NOUSEID * self._mpc._ones(self._N, self._bsz).to(torch.long) # (N, b)
            valid_ts: Tensor  = self._mpc._zeros(self._N, self._bsz).to(torch.bool) # (N, b)
            status_ts: Tensor = -1 * self._mpc._ones(self._N, self._bsz).to(torch.long) # (N, b)
            x_ts: Tensor      = self._mpc._zeros(self._N, self._bsz, self._T+1, self._nx) # (N, b, T+1, nx)
            b_ts: Tensor      = self._mpc._zeros(self._N, self._bsz, self._T+1, self._nb) # (N, b, T+1, nb)
            pref_ts: Tensor   = self._mpc._zeros(self._N, self._bsz, self._T+1, 2) # (N, b, T+1, 2)
            psiref_ts: Tensor = self._mpc._zeros(self._N, self._bsz, self._T+1, 1) # (N, b, T+1, 1)
            vref_ts: Tensor   = self._mpc._zeros(self._N, self._bsz, self._T+1, 1) # (N, b, T+1, 1)
            mask_ts: Tensor   = self._mpc._zeros(self._N, self._bsz, self._nobs) # (N, b, nh)
            steps: List[Dict] = [dict() for _ in range(self._bsz)] # (b, )
            episode_lens      = self._mpc._zeros(self._bsz).to(torch.int32)
            converged_nums    = self._mpc._zeros(self._bsz).to(torch.int32)
            gamma_ts: Tensor  = self._mpc._zeros(self._N, self._bsz, self._T, self._nb, self._mpc._m) # (N, b, T, nb, m)
            u_ts: Tensor      = self._mpc._zeros(self._N, self._bsz, self._T, self._nu) # (N, b, T, nu)
            slack_ts: Tensor  = self._mpc._zeros(self._N, self._bsz, self._T+1, 2*self._nb) # (N, b, T+1, 2*nb)

            # Collect Data
            self._mpc.reset()
            self._env.reset_async()
            ids, obses, _, _, _, info = self._env.recv_step(self._bsz)
            status: dict = dict()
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
                ego_states = self._env.recv_egostate() # (bud, nx)
                x_curr = self._mpc._tensor(ego_states) # (bud, nx)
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

                # push data into buffer
                valid: Tensor = (sqp_status == SQPStatus.CONVERGED.value) # (bud, )
                idsts: Tensor = self._mpc._tensor(ids).to(torch.long)
                vids: Tensor = idsts[valid] # (bv, )
                fids: Tensor = idsts[~valid] # (bnv, )
                x  = zeta_full[..., :self._nx] # (bud, T+1, nx)
                br = self._mpc._barrier.forward(x, self._mpc.tcon(params['barrier'], 'full')) # (bud, T+1, nb)

                env_id_ts[k, idsts]    = idsts
                valid_ts[k, idsts]     = valid
                status_ts[k, idsts]    = sqp_status.detach()

                x_ts[k, vids]          = x[valid]
                b_ts[k, vids]          = br[valid]
                x_ts[k, fids]          = x[~valid].detach()
                b_ts[k, fids]          = br[~valid].detach()

                pref_ts[k, idsts]       = prefs
                psiref_ts[k, idsts]     = psirefs
                vref_ts[k, idsts]       = vrefs
                mask_ts[k, idsts]       = masks
                episode_lens[idsts]   += 1
                converged_nums[idsts] += valid
                gamma_ts[k, idsts]      = self._mpc._gamma.detach()
                u_ts[k, idsts]          = zeta_full[:, :self._T, self._nx: self._ntau].detach()
                slack_ts[k, idsts]      = zeta_full[:, :, self._ntau:].detach()
                for i, item in zip(ids, info): steps[i] = item

                dones = (terminateds | truncateds).flatten() # (bud, )
                undone_ids = ids[~dones]
                if len(undone_ids) == 0: break

            safe_arrive: int = 0
            crash: int = 0
            out: int = 0
            completion: float = 0.0
            specfo: List[str] = []

            for i, step in enumerate(steps):
                safe_arrive += float(bool(step['arrive_dest']) and not bool(step['crash']) and not bool(step['out_of_road']))
                crash       += float(bool(step['crash_vehicle']))
                out         += float(bool(step['out_of_road']))
                completion  += float(step['route_completion'])

                if step['crash']:
                    mti = 'crash_vehicle' if step['crash_vehicle'] else 'crash_other'
                elif step['out_of_road']:
                    mti = 'out_of_road'
                elif step['arrive_dest']:
                    mti = 'safe_arrive'
                else:
                    mti = 'unfinished'
                
                rc = step['route_completion'] * 100
                specfo.append(f'seed{self._start_seed+i}: ({mti}, {rc:.2f}%)')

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
            loss_track: Tensor = self._valid_mean(objs.mean(dim=(2, 3)), valid_ts)

            # safety
            bvc = b_ts[..., :self._nobs] # (N, b, T+1, nh)
            brd = b_ts[..., self._nobs:] # (N, b, T+1, 2)
            mk  = mask_ts # (N, b, nh)
            rkvc = self._step_risk(bvc, margin=0.5, mask=mk)
            rkrd = self._step_risk(brd, margin=0.2)
            loss_vc = self._get_risk_loss(rkvc, valid_ts, beta=0.7, topk=0.1)
            loss_rd = self._get_risk_loss(rkrd, valid_ts, beta=0.7, topk=0.1)
            loss_safety = w2 * loss_vc + w3 * loss_rd

            lstk = loss_track.detach().item()
            lssf = loss_safety.detach().item()
            rkvc_mean = self._valid_mean(rkvc, valid_ts).detach().item()
            rkrd_mean = self._valid_mean(rkrd, valid_ts).detach().item()

            # save ckpt
            if (epoch + 1) % 1 == 0: self.save_ckpt(epoch, [optimct, optimbr], outcomes[epoch], [lstk, lssf], path=f'epoch_{epoch}.pt')
            
            optimct.zero_grad()
            optimbr.zero_grad()
            
            (w1 * loss_track).backward(inputs=tuple(self._mpc._cost.parameters()), retain_graph=True)
            loss_safety.backward(inputs=tuple(self._mpc._barrier.parameters()))

            torch.nn.utils.clip_grad_norm_(self._mpc.parameters(), float('inf'), error_if_nonfinite=True)
            optimct.step()
            optimbr.step()

            self.save_ckpt(epoch, [optimct, optimbr], path='latest.pt')
            self._write_log(f'Train {epoch}, track: {lstk:4f}, safety: {lssf:4f}', mode='a')
            self._write_log('{}'.format(', '.join(specfo)), mode='a')

            if False:
                edata = env_id_ts.permute(1, 0).cpu().detach().numpy().reshape(-1, 1); elabels = ['env_id']
                xdata = self._todata(x_ts);      xlabels  = [f'{l}{t}' for t in range(self._T+1) for l in XLABEL]
                udata = self._todata(u_ts);      ulabels  = [f'{l}{t}' for t in range(self._T) for l in ULABEL]
                bdata = self._todata(b_ts);      blabels  = [f'b{l}{t}' for t in range(self._T+1) for l in BLABEL]
                gmdata = self._todata(gamma_ts); gmlabels = [f'g{l}[{m}]{t}' for t in range(self._T) for l in BLABEL for m in range(self._mpc._m)]
                skdata = self._todata(slack_ts); sklabels = [f's1{l}{t}' for t in range(self._T) for l in BLABEL] + [f's2{l}{t}' for t in range(self._T) for l in BLABEL]
                data = np.concatenate([edata, xdata, udata, bdata, gmdata, skdata], axis=-1)
                df = pd.DataFrame(data, columns=elabels+xlabels+ulabels+blabels+gmlabels+sklabels)
                df.to_csv(os.path.join(self._data_path, f'epoch{epoch}.csv'), index=False)
            else:
                np.savez_compressed(
                    os.path.join(self._data_path, f'epoch{epoch}.npz'),
                    env_id        = self._tp(env_id_ts),
                    status        = self._tp(status_ts),
                    valid         = self._tp(valid_ts),
                    x             = self._tp(x_ts),
                    u             = self._tp(u_ts),
                    barrier       = self._tp(b_ts),
                    gamma         = self._tp(gamma_ts),
                    slack         = self._tp(slack_ts),
                    pref          = self._tp(pref_ts),
                    psiref        = self._tp(psiref_ts),
                    vref          = self._tp(vref_ts),
                    mask          = self._tp(mask_ts),
                    episode_lens  = self._tp(episode_lens),
                    converged_num = self._tp(converged_nums),
                )

            self._writer.add_scalars('train/loss', {'track': lstk, 'safety': lssf}, epoch)
            self._writer.add_scalars('train/risk', {'veh_mean': rkvc_mean, 'rd_mean': rkrd_mean}, epoch)
            self._writer.add_scalars('train/episode_len', {'episode_len': outcomes[epoch]['episode_len']}, epoch)
            self._writer.add_scalars('train/safe_arrive', {'safe_arrive': outcomes[epoch]['safe_arrive']}, epoch)
            self._writer.add_scalars('train/crash', {'crash': outcomes[epoch]['crash']}, epoch)
            self._writer.add_scalars('train/out', {'out': outcomes[epoch]['out']}, epoch)
            self._writer.add_scalars('train/completion', {'completion': outcomes[epoch]['completion']}, epoch)
            self._writer.add_scalars('train/sqp_sr', {'sqp_sr': outcomes[epoch]['sqp_sr']}, epoch)
        

    def save_ckpt(self, epoch: int, optimizers: List[torch.optim.Optimizer], metrics: Optional[Dict]=None, losses: Optional[List[float]]=None, path: str = 'ckpt.pt'):
        ckpt = {
            'epoch': epoch,
            'state_dict': self._mpc.state_dict(),
            'optimizers': [None if optim is None else optim.state_dict() for optim in optimizers],
            'metrics': metrics,
            'losses': losses,
        }
        torch.save(ckpt, os.path.join(self._ckpt_path, path))

    def _todata(self, M: Tensor) -> ndarray:
        '''
        M[N, b, T+1, *n]
        '''
        M: ndarray = M.permute(1, 0, 2, 3).cpu().detach().numpy().reshape(self._bsz*self._N, -1) # (b*N, (T+1)*(*n))
        return M

    def _tp(self, x: Tensor) -> ndarray:
        return x.detach().cpu().numpy()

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
