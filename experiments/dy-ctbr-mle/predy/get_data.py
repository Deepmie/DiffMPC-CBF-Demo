from diffmpc_cbf import DmcfAdad
from diffmpc_cbf.utils import *
from diffmpc_cbf.base import SQPStatus, SystemParams
from apps.metadrive.env import ParallelEnv, get_config
import torch
import numpy as np
from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from metadrive import MetaDriveEnv
from system import *
from predy.trainer import DyPreTrainer
import matplotlib.pyplot as plt
import random
from math import pi
from copy import deepcopy
import pandas as pd
import os
from tqdm import tqdm

XLABEL = ['px', 'py', 'psi', 'v', 'vy', 'r', 'dltpr']
ULABEL = ['a', 'dlt']

class Collector:
    def __init__(
            self,
            nx: int,
            nu: int,
            T: int,
            N: int,
            delta_t: float,
            vref: float,
            nobs: int,
            aref: float,
            umin: ndarray,
            umax: ndarray,
            batch_size: int,
            start_seed: int,
            num_scens: int,
            dtype: torch.dtype,
            device: torch.device,
            root_path: str='examples/metadrive-parallel/experiments/dy-ctbr-mle/predy/data',
        ):
        self._nx = nx
        self._nu = nu
        self._T  = T
        self._N  = N
        self._delta_t = delta_t
        self._vref = vref
        self._nobs = nobs
        self._nb = self._nobs + 2
        self._aref = aref
        self._umin = umin
        self._umax = umax
        self._bsz = batch_size
        self._start_seed = start_seed
        self._num_scens = num_scens
        self._dtype = dtype
        self._device = device
        self._seeds = [start_seed + i for i in range(num_scens)]
        self._root_path = root_path
        self._ntau = nx + nu

    def collect(self) -> Tuple[ndarray, ndarray, ndarray, ndarray]:
        env_ids_idm, x_idm, y_idm, label_idm = self.from_idm()
        env_ids_idn, x_idn, y_idn, label_idn = self.from_idm_noisy()
        env_ids_mpc, x_mpc, y_mpc, label_mpc = self.from_mpc()

        envs = np.concatenate([env_ids_idm, env_ids_idn, env_ids_mpc], axis=0)
        xs = np.concatenate([x_idm, x_idn, x_mpc], axis=0)
        ys = np.concatenate([y_idm, y_idn, y_mpc], axis=0)
        labels = np.concatenate([label_idm, label_idn, label_mpc], axis=0)

        data_label = ['env_id', 'label'] + XLABEL + ULABEL + [f'{n}_pred' for n in XLABEL] # (2+T*ntau+nx)
        data = np.concatenate([envs, labels, xs, ys], axis=-1)
        df = pd.DataFrame(data, columns=data_label)
        df.to_csv(os.path.join(self._root_path, 'dynamic.csv'), index=False)
        return envs, xs, ys, labels

    def from_idm(self) -> Tuple[ndarray, ndarray, ndarray, ndarray]:
        env_ids, xs, ys, labels, env = self._from_idm()
        env.close()
        return env_ids, xs, ys, labels

    def from_idm_noisy(self) -> Tuple[ndarray, ndarray, ndarray, ndarray]:
        env_ids, xs, ys, labels, env = self._from_idm_noisy()
        env.close()
        return env_ids, xs, ys, labels

    def from_mpc(self) -> Tuple[ndarray, ndarray, ndarray, ndarray]:
        env_ids, xs, ys, labels, env = self._from_mpc()
        env.close()
        return env_ids, xs, ys, labels

    def _from_idm(self) -> Tuple[ndarray, ndarray, ndarray, ndarray, MetaDriveEnv]:
        env = ParallelEnv(
            num = self._bsz,
            config = get_config(self._num_scens, self._start_seed, True),
            nx = self._nx,
            nu = self._nu,
            T = self._T,
            delta_t = self._delta_t,
            vref = self._vref,
            nobs = self._nobs,
            aref = self._aref,
            seeds = self._seeds,
        )

        env.reset_async()
        ids, obses, _, _, _, info = env.recv_step(self._bsz)
        undone_ids = np.arange(0, self._bsz, dtype=np.int32)
        delta_prev = np.zeros([self._bsz, 1])
        actions = np.zeros([self._bsz, self._nu])
        
        env_ls: List[ndarray] = []
        x_ls: List[ndarray] = []
        y_ls: List[ndarray] = []

        for k in range(self._N):
            env.get_ego_state_async(undone_ids)
            ego_states = env.recv_egostate() # (bud, nx-1)
            x_curr = np.concatenate([ego_states, delta_prev[undone_ids]], axis=-1) # (bud, nx)

            env.step_async(actions, undone_ids)
            ids, obses, rewards, terminateds, truncateds, info = env.recv_step()

            env.act2ctrl_async(undone_ids)
            controls = env.recv_act2ctrl() # (bud, nu)
            delta_prev[undone_ids] = controls[:, 1:2] # (bud, 1)
            x_curr_tau = np.concatenate([x_curr, controls], axis=-1) # (bud, ntau)

            env.get_ego_state_async(undone_ids)
            ego_states = env.recv_egostate() # (bud, nx-1)
            x_next = np.concatenate([ego_states, delta_prev[undone_ids]], axis=-1) # (bud, nx)

            env_ls.append(ids.copy()) # (bv, )
            x_ls.append(x_curr_tau) # (bud, ntau)
            y_ls.append(x_next) # (bud, nx)
            dones = (terminateds | truncateds).flatten() # (bud, )
            undone_ids = ids[~dones]
            if len(undone_ids) == 0: break

        env_idns = np.concatenate(env_ls, axis=0).reshape(-1, 1) # (N, 1)
        xns      = np.concatenate(x_ls, axis=0) # (N, ntau)
        yns      = np.concatenate(y_ls, axis=0) # (N, nx)
        labelns  = np.full([env_idns.shape[0], 1], 'IDMPolicy') # (N, 1)
        return env_idns, xns, yns, labelns, env

    def _from_idm_noisy(self, noisy_start: int=20, rho: float=0.85) -> Tuple[ndarray, ndarray, ndarray, ndarray, MetaDriveEnv]:
        sigma = np.array([1.5, 10.0 * pi / 180.0], dtype=np.float64) # (nu, )
        env = ParallelEnv(
            num = self._bsz,
            config = get_config(self._num_scens, self._start_seed, False),
            nx = self._nx,
            nu = self._nu,
            T = self._T,
            delta_t = self._delta_t,
            vref = self._vref,
            nobs = self._nobs,
            aref = self._aref,
            seeds = self._seeds,
        )

        env.reset_async()
        ids, obses, _, _, _, info = env.recv_step(self._bsz)
        noise = np.zeros([self._bsz, self._nu])
        undone_ids = np.arange(0, self._bsz, dtype=np.int32)
        delta_prev = np.zeros([self._bsz, 1])
        
        env_ls: List[ndarray] = []
        x_ls: List[ndarray] = []
        y_ls: List[ndarray] = []

        for k in range(self._N):
            env.get_ego_state_async(undone_ids)
            ego_states = env.recv_egostate() # (bud, nx-1)
            x_curr = np.concatenate([ego_states, delta_prev[undone_ids]], axis=-1) # (bud, nx)

            env.get_idm_ctrl_async(undone_ids)
            u_idm = env.recv_idm_ctrl()

            if k >= noisy_start:
                xi = np.random.randn(len(undone_ids), self._nu) # (bud, nu)
                noise[undone_ids] = rho * noise[undone_ids] + np.sqrt(1.0 - rho**2) * sigma * xi # (bud, nu)
                u_cmd = u_idm + noise[undone_ids]
            else:
                u_cmd = u_idm
            u_cmd = np.clip(u_cmd, self._umin, self._umax)

            env.ctrl2act_async(u_cmd, undone_ids)
            actions = env.recv_ctrl2act()
            env.step_async(actions, undone_ids)
            ids, obses, rewards, terminateds, truncateds, info = env.recv_step()

            env.act2ctrl_async(undone_ids)
            controls = env.recv_act2ctrl() # (bud, nu)
            delta_prev[undone_ids] = controls[:, 1:2] # (bud, 1)
            x_curr_tau = np.concatenate([x_curr, controls], axis=-1) # (bud, ntau)

            env.get_ego_state_async(undone_ids)
            ego_states = env.recv_egostate() # (bud, nx-1)
            x_next = np.concatenate([ego_states, delta_prev[undone_ids]], axis=-1) # (bud, nx)

            env_ls.append(ids.copy()) # (bv, )
            x_ls.append(x_curr_tau) # (bud, ntau)
            y_ls.append(x_next) # (bud, nx)
            dones = (terminateds | truncateds).flatten() # (bud, )
            undone_ids = ids[~dones]
            if len(undone_ids) == 0: break

        env_idns   = np.concatenate(env_ls, axis=0).reshape(-1, 1) # (N, 1)
        xns        = np.concatenate(x_ls, axis=0) # (N, ntau)
        yns        = np.concatenate(y_ls, axis=0) # (N, nx)
        labelns    = np.full([env_idns.shape[0], 1], 'IDM-NoisePolicy') # (N, 1)
        return env_idns, xns, yns, labelns, env

    def _from_mpc(
            self,
            m: int = 2,
            L_wb: float = 2.46894,
            L_body: float = 4.515,
            lr: float = 1.4166,
            W: float = 1.852,
            yaw_gain: float = 0.55,
            road_margin: float = 0.15,
            slack_weight: float = [1e3, 1e3],
            eps: float = 1e-3,
        ) -> Tuple[ndarray, ndarray, ndarray, ndarray, MetaDriveEnv]:
        env = ParallelEnv(
            num = self._bsz,
            config = get_config(self._num_scens, self._start_seed, False),
            nx = self._nx,
            nu = self._nu,
            T = self._T,
            delta_t = self._delta_t,
            vref = self._vref,
            nobs = self._nobs,
            aref = self._aref,
            seeds = self._seeds,
        )
        cost    = MetaDriveCost(self._nx, self._nu, self._nobs+2, self._T, self._vref, self._device, self._dtype)
        dynamic = MetaDriveDynamicBicycleModel(self._nx, self._nu, self._T, L_wb, lr, self._delta_t, yaw_gain, eps, self._device, self._dtype)
        barrier = MetaDriveBarrier(self._nx, self._nu, self._nb, self._T, m, L_body, W, eps, self._delta_t, road_margin, self._device, self._dtype)
        mpc = DmcfAdad(
            nx             = self._nx,
            nu             = self._nu,
            nb             = self._nb,
            T              = self._T,
            m              = m,
            max_batch_size = self._bsz,
            cost           = cost,
            dynamic        = dynamic,
            barrier        = barrier,
            umin           = torch.as_tensor(self._umin, dtype=self._dtype, device=self._device),
            umax           = torch.as_tensor(self._umax, dtype=self._dtype, device=self._device),
            two_order_mode = 'heading',
            device         = self._device,
            dtype          = self._dtype,
            slack_weight   = slack_weight,
            dynamic_hidden = 'nouse',
        )
        nv = mpc._nv
        vardim = mpc._vardim
        
        env.reset_async()
        ids, obses, _, _, _, info = env.recv_step(self._bsz)
        noise = np.zeros([self._bsz, self._nu])
        undone_ids = np.arange(0, self._bsz, dtype=np.int32)
        delta_prev = mpc._zeros(self._bsz, 1)

        env_ls: List[Tensor] = []
        x_ls: List[Tensor] = []
        y_ls: List[Tensor] = []

        for k in tqdm(range(self._N)):
            # get transitor data
            env.get_transitor_data_async(undone_ids)
            prefs, psirefs, nlefts, nrights, vrefs, poses, headings, lengths, widths, masks = env.recv_transitor()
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
            env.get_ego_state_async(undone_ids)
            ego_states = env.recv_egostate() # (bud, nx-1)
            x_curr = mpc._tensor(ego_states) # (bud, nx-1)
            x_curr = torch.concat([x_curr, delta_prev[undone_ids]], dim=-1) # (bud, nx)

            # solve mpc
            zeta, sqp_status = mpc.forward(x_curr, params, env_ids=undone_ids) # (bud, vd)
            pad = zeta.new_zeros(zeta.shape[0], (self._T+1) * nv - vardim)
            zeta_full = torch.concat([zeta, pad], dim=-1).view(zeta.shape[0], self._T+1, nv) # (bud, T+1, nv)

            # interaction with parallel env
            u_envs = zeta[:, self._nx: self._ntau].detach().clone() # (bud, nu)
            delta_prev[undone_ids] = u_envs[:, 1:2] # (bud, 1)
            env.ctrl2act_async(u_envs, undone_ids)
            actions = env.recv_ctrl2act()
            env.step_async(actions, undone_ids)
            ids, obses, rewards, terminateds, truncateds, info = env.recv_step()

            # get ego next state
            env.get_ego_state_async(undone_ids)
            ego_states = env.recv_egostate() # (bud, nx-1)
            x_next = mpc._tensor(ego_states) # (bud, nx-1)
            x_next = torch.concat([x_next, delta_prev[undone_ids]], dim=-1) # (bud, nx)

            # push data into buffer
            valid: Tensor = (sqp_status == SQPStatus.CONVERGED.value) # (bud, )
            idsts: Tensor = mpc._tensor(ids)
            env_ls.append(idsts[valid]) # (bv, )
            x_ls.append(zeta_full[valid, 0, :self._ntau]) # (bv, ntau)
            y_ls.append(x_next[valid]) # (bv, nx)

            dones = (terminateds | truncateds).flatten() # (bud, )
            undone_ids = ids[~dones]
            if len(undone_ids) == 0: break

        env_idns = torch.concat(env_ls, dim=0).unsqueeze(-1).detach().cpu().numpy() # (N, 1)
        xns      = torch.concat(x_ls, dim=0).detach().cpu().numpy() # (N, ntau)
        yns      = torch.concat(y_ls, dim=0).detach().cpu().numpy() # (N, nx)
        labelns  = np.full([env_idns.shape[0], 1], 'MPCPolicy') # (N, 1)
        return env_idns, xns, yns, labelns, env

    def _np2ts(self, *n: ndarray) -> List[Tensor]:
        return [torch.as_tensor(ni, device=self._device, dtype=self._dtype) for ni in n]