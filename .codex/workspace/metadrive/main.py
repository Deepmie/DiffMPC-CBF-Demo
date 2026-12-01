from diffmpc_cbf_cp import DiffMPCBF, Tau
from diffmpc_cbf_cp.utils import *
from diffmpc_cbf_cp.base import SQPStatus
import torch
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from numpy import ndarray
from .env import *
from .transitor import Transitor
from metadrive.envs import MetaDriveEnv
from metadrive.component.vehicle.vehicle_type import BaseVehicle, DefaultVehicle
from metadrive.component.navigation_module.node_network_navigation import NodeNetworkNavigation
from metadrive.component.road_network.node_road_network import NodeRoadNetwork
from metadrive.component.lane.pg_lane import PGLane
from metadrive.utils.doc_utils import generate_gif
from .system import *
from typing import List, Tuple
from datetime import datetime
import matplotlib.pyplot as plt
import time
import random
import os
from copy import deepcopy
from math import pi
from PIL import Image
from PIL.Image import Image as PILImage
import shutil
import json

class Trainer:
    def __init__(
            self,
            env: MetaDriveEnv,
            mpc: DiffMPCBF,
            delta_t: float,
            N: int,
            num_epoch: int,
            lr: float,
            loss_weight: List[float],
            buffer_size: int,
            update_freq: int,
            vref: float,
            yref: float,
            gamma: float,
            dtype: torch.dtype,
            device: torch.device,
            seed: int,
            train_log_path: str = './log/train.txt',
            tensorboard_log_path: str = './log/exp',
            eval_gif_path: str = './log/eval',
        ):
        self._env = env
        self._mpc = mpc
        self._delta_t = delta_t

        # train params
        self._N = N
        self._num_epoch = num_epoch
        self._lr = lr
        self._loss_weight = loss_weight
        self._buffer_size = buffer_size
        self._update_freq = update_freq
        self._vref = vref
        self._yref = yref
        self._gamma = gamma
        self._dtype = dtype
        self._device = device
        self._seed = seed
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
        self._eval_nums: int = 0
        self._n_total = self._N * (self._T + 1)
        self._update_step: int = self._update_freq // self._buffer_size

        # create transitor
        self._env.reset()
        self._transitor = Transitor(self._env, self._T, self._delta_t)
        
        if os.path.exists(tensorboard_log_path):
            shutil.rmtree(tensorboard_log_path)
        self._writer = SummaryWriter(log_dir=tensorboard_log_path)
            

    def train(self):
        _cw = self._mpc._ones(self._T+1); _cw[-1] = 10.0
        lsply: float = 0.0
        lsdym: float = 0.0
        w1, w2 = self._loss_weight

        self._write_log('Start to Training!😄')
        # set optim
        optimizer_ply = torch.optim.Adam(list(self._mpc._cost.parameters()) + list(self._mpc._barrier.parameters()), lr=self._lr)
        optimizer_dym = torch.optim.Adam(list(self._mpc._dynamic.parameters()), lr=self._lr)
        optimizer_ply.zero_grad()
        optimizer_dym.zero_grad()
        diag_path = os.environ.get('DIAG_PATH')
        diag_file = open(diag_path, 'w') if diag_path else None
        policy_params = list(self._mpc._cost.parameters()) + list(self._mpc._barrier.parameters())

        for epoch in range(self._num_epoch):
            _ego, _traffic = self._reset()

            xs: List[Tensor] = []
            bs: List[Tensor] = []
            prefs: List[Tensor] = []
            psirefs: List[Tensor] = []
            us: List[Tensor] = []
            x_currs: List[Tensor] = []
            x_nexts: List[Tensor] = []

            # Collect Data
            buffer_nums: int = 0
            for k in range(self._N):
                # build params
                pvc, psivc, lenvc, widvc, maskvc  = self._transitor._predict_traffic_info(_ego, _traffic, self._nobs)
                pref, psiref, nleft, nright = self._transitor._path_planning(_ego, self._vref)
                pvc, psivc, lenvc, widvc, maskvc, pref, psiref, nleft, nright = self._np2ts(pvc, psivc, lenvc, widvc, maskvc, pref, psiref, nleft, nright)

                params = {
                    'cost': {'pref': pref, 'psiref': psiref, 'vref': self._vref},
                    'barrier': {
                        'pvc': pvc, 'psivc': psivc, 'lenvc': lenvc, 'widvc': widvc, 'maskvc': maskvc, 'gamma': self._gamma,
                        'pref': pref, 'psiref': psiref, 'nleft': nleft, 'nright': nright,
                    },
                }
                x_curr = self._mpc._tensor([_ego.position[0], _ego.position[1], _ego.heading_theta, _ego.speed]) # (nx, )
                zeta, sqp_status = self._mpc.forward(x_curr, params)
                if sqp_status != SQPStatus.CONVERGED: raise RuntimeError(f'SQP solve failed. Reason: {sqp_status}.')
                pad = zeta.new_zeros((self._T+1) * self._nv - self._vardim)
                zeta_full = torch.concat([zeta, pad]).view(self._T+1, self._nv) # with graph

                # interaction with env
                u_env = zeta[self._nx: self._ntau].detach().clone() # (nu, )
                action: ndarray = self._control_to_action(u_env, _ego)
                obs, reward, terminated, truncated, info = self._env.step(action)
                x_next = self._mpc._tensor([_ego.position[0], _ego.position[1], _ego.heading_theta, _ego.speed]) # (nx, )

                # push data into buffer
                # policy need
                xs.append(zeta_full[:, :self._nx]) # (T+1, nx)
                bs.append(
                    self._mpc._barrier.forward(zeta_full[:, :self._nx], self._mpc.tcon(params['barrier'], 'full'))
                ) # (T+1, nb)
                prefs.append(pref) # (T+1, 2)
                psirefs.append(psiref) # (T+1, 1)
                # dynamic need
                us.append(u_env) # (nu, )
                x_currs.append(x_curr.detach()) # (nx, )
                x_nexts.append(x_next.detach()) # (nx, )
                buffer_nums += 1

                if buffer_nums >= self._buffer_size:
                    _xs = torch.stack(xs) # (bf, T+1, nx)
                    _bs = torch.stack(bs) # (bf, T+1, nb)
                    _prefs = torch.stack(prefs) # (bf, T+1, 2)
                    _psirefs = torch.stack(psirefs) # (bf, T+1, 1)

                    # policy backward
                    es, en, epsi = self._get_lateral_error(_xs, _prefs, _psirefs)
                    obj_sums = (_cw.view(1, self._T+1, 1) * (
                        es.square() + en.square() + epsi.square() + (_xs[..., 3: 4] - self._vref).square()
                    )) # (bf, T+1, 1)
                    safe_sums = (torch.nn.functional.relu(-_bs)).square() # (bf, T+1, nb)
                    policy_sums = obj_sums.sum() + safe_sums.sum()
                    if diag_file is not None and k < 80:
                        speed_sum = (_cw.view(1, self._T+1, 1) * (_xs[..., 3:4] - self._vref).square()).sum()
                        other_sum = obj_sums.sum() - speed_sum
                        record = {
                            'epoch': epoch, 'steps': [k + 2 - self._buffer_size, k + 1],
                            'speed_initial_mean': float(_xs[:, 0, 3].detach().mean().item()),
                            'longitudinal_loss_sum': float((_cw.view(1, self._T+1, 1) * es.square()).detach().sum().item()),
                            'lateral_loss_sum': float((_cw.view(1, self._T+1, 1) * en.square()).detach().sum().item()),
                            'heading_loss_sum': float((_cw.view(1, self._T+1, 1) * epsi.square()).detach().sum().item()),
                            'speed_loss_sum': float(speed_sum.detach().item()),
                            'other_loss_sum': float(other_sum.detach().item()),
                            'safe_loss_sum': float(safe_sums.detach().sum().item()),
                        }
                        grads_before = [p.grad.detach().clone() if p.grad is not None else None for p in policy_params]
                    loss_policy_partial = policy_sums / self._n_total
                    (loss_policy_partial / self._update_step).backward()
                    if diag_file is not None and k < 80:
                        delta_sq = 0.0
                        for p, before in zip(policy_params, grads_before):
                            if p.grad is not None:
                                delta = p.grad.detach() if before is None else p.grad.detach() - before
                                delta_sq += float(delta.square().sum().item())
                        record['microbatch_grad_norm'] = delta_sq ** 0.5
                        diag_file.write(json.dumps(record) + '\n')
                        diag_file.flush()

                    lsply += policy_sums.item()
                    buffer_nums = 0
                    # release memory
                    xs.clear(); bs.clear(); prefs.clear(); psirefs.clear() # delete other graphs
                    del es, en, epsi, obj_sums, safe_sums, policy_sums, loss_policy_partial, _xs, _bs, _prefs, _psirefs, zeta, zeta_full, pad
                    if self._device.type == 'cuda': torch.cuda.empty_cache()

                if (k + 1) % self._update_freq == 0:
                    # dynamic backward
                    _us = torch.stack(us) # (uf, nu)
                    _x_currs = torch.stack(x_currs) # (uf, nx)
                    _x_nexts = torch.stack(x_nexts) # (uf, nx)
                    _taus = torch.concat([_x_currs, _us], dim=-1) # (uf, ntau)
                    x_preds: Tensor = self._mpc._dynamic.forward(_taus, dict())
                    loss_dynamic = (x_preds - _x_nexts).square().mean()
                    loss_dynamic.backward()
                    lsdym = loss_dynamic.item()
                    optimizer_ply.step(); optimizer_ply.zero_grad()
                    optimizer_dym.step(); optimizer_dym.zero_grad()

                    lstot = lsply + lsdym
                    self._writer.add_scalars('loss', {'total': lstot, 'policy': lsply, 'dynamic': lsdym}, epoch)
                    self._write_log(f'Progress {epoch}|{k+1}, policy: {lsply:4f}, dynamic: {lsdym:4f}', mode='a')
                    lsply = 0.0; lsdym = 0.0
                    us.clear(); x_currs.clear(); x_nexts.clear()
                    del _us, _x_currs, _x_nexts, _taus, x_preds, loss_dynamic
                    if self._device.type == 'cuda': torch.cuda.empty_cache()

                    # if (epoch+1) % 10 == 0:
                        # lstot_el, lsply_el, lsdym_el = self.eval()

                if terminated or truncated:
                    if diag_file is not None:
                        diag_file.write(json.dumps({'epoch': epoch, 'reset_after_step': k + 1, 'terminated': bool(terminated), 'truncated': bool(truncated)}) + '\n')
                        diag_file.flush()
                    _ego, _traffic = self._reset()
        if diag_file is not None:
            diag_file.close()
        return lstot, lsply, lsdym
        
    def eval(self):
        _cw = self._mpc._ones(self._T+1); _cw[-1] = 10.0
        w1, w2 = self._loss_weight

        # self._write_log('Evaluate:')
        _ego, _traffic = self._reset()
        
        xs: List[Tensor] = []
        us: List[Tensor] = []
        bs: List[Tensor] = []
        xcurrs: List[Tensor] = []
        xnexts: List[Tensor] = []
        prefs: List[Tensor] = []
        psirefs: List[Tensor] = []
        frames: List[PILImage] = []

        # one episode
        for k in range(self._N):
            # build params
            pvc, psivc, lenvc, widvc, maskvc  = self._transitor._predict_traffic_info(_ego, _traffic, self._nobs)
            pref, psiref, nleft, nright = self._transitor._path_planning(_ego, self._vref)
            pvc, psivc, lenvc, widvc, maskvc, pref, psiref, nleft, nright = self._np2ts(pvc, psivc, lenvc, widvc, maskvc, pref, psiref, nleft, nright)

            params = {
                'cost': {'pref': pref, 'psiref': psiref, 'vref': self._vref},
                'barrier': {
                    'pvc': pvc, 'psivc': psivc, 'lenvc': lenvc, 'widvc': widvc, 'maskvc': maskvc, 'gamma': self._gamma,
                    'pref': pref, 'psiref': psiref, 'nleft': nleft, 'nright': nright,
                },
            }
            x_curr = self._mpc._tensor([_ego.position[0], _ego.position[1], _ego.heading_theta, _ego.speed])
            zeta, sqp_status = self._mpc.forward(x_curr, params)
            if sqp_status != SQPStatus.CONVERGED: raise RuntimeError(f'SQP solve failed. Reason: {sqp_status}.')
            
            # build full
            pad = zeta.new_zeros((self._T+1) * self._nv - self._vardim)
            zeta_full = torch.concat([zeta, pad]).view(self._T+1, self._nv)

            u_env = zeta[self._nx: self._ntau].detach()
            action: ndarray = self._control_to_action(u_env, _ego)
            obs, reward, terminated, truncated, info = self._env.step(action)
            
            x_next = self._mpc._tensor([_ego.position[0], _ego.position[1], _ego.heading_theta, _ego.speed])

            # collect traning data
            xs.append(zeta_full[:, :self._nx]) # (T+1, nx)
            us.append(u_env) # (nu, )
            bs.append(
                self._mpc._barrier.forward(zeta_full[:, :self._nx], self._mpc.tcon(params['barrier'], 'full')).flatten()
            ) # (T+1, nb)
            xcurrs.append(x_curr) # (nx, )
            xnexts.append(x_next)
            prefs.append(pref)
            psirefs.append(psiref)
            frames.append(self._env.render(**render_kwargs))

            if terminated or truncated:
                break

        _xs = torch.stack(xs) # (N, T+1, nx)
        _us = torch.stack(us) # (N, nu)
        _bs = torch.stack(bs) # (N, nb)
        _xcurrs = torch.stack(xcurrs) # (N, nx)
        _xnexts = torch.stack(xnexts) # (N, nx)
        _taus = torch.concat([_xcurrs, _us], dim=-1) # (N, ntau)
        _prefs = torch.stack(prefs) # (N, T+1, 2)
        _psirefs = torch.stack(psirefs) # (N, T+1, 1)

        # step1: policy training
        es, en, epsi = self._get_lateral_error(_xs, _prefs, _psirefs)
        loss_obj = (_cw.view(1, self._T+1, 1) * (
            es.square() + en.square() + epsi.square() + (_xs[..., 3: 4] - self._vref).square()
        )).mean()
        # loss_control = us.square().mean()
        loss_safe = (torch.nn.functional.relu(-_bs)).square().mean()
        loss_policy: Tensor = w1*loss_obj + w2*loss_safe

        # step2: dynamic training
        xpreds = self._mpc._dynamic.forward(_taus, dict()) # (N, nx)
        loss_dynamic: Tensor = (xpreds - _xnexts).square().mean()

        lsply = loss_policy.item()
        lsdym = loss_dynamic.item()
        lstot = lsply + lsdym

        # finally process
        generate_gif(frames, os.path.join(self._eval_gif_path, f'eval{self._eval_nums}.gif'))
        self._eval_nums += 1
        return lstot, lsply, lsdym

    def _reset(self, seed: Optional[int]=None) -> Tuple[DefaultVehicle, List[BaseVehicle]]:
        obs, info = self._env.reset()
        self._mpc.reset()
        _ego: DefaultVehicle = self._env.agent
        _traffic: List[BaseVehicle] = list(self._env.engine.traffic_manager.traffic_vehicles)
        return _ego, _traffic
        
    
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

    def _control_to_action(self, control: Tensor, vehicle: DefaultVehicle) -> ndarray: # (2, )
        a, delta = control.cpu().numpy()
        mass = vehicle.MASS
        f_engine: float = vehicle.config['max_engine_force']
        f_brake: float = vehicle.config['max_brake_force']
        s_max = np.deg2rad(float(vehicle.max_steering))
        steer = np.clip(delta / s_max, -1.0, 1.0)
        if a >= 0.0:
            throttle = np.clip(mass * a / (4.0 * f_engine), 0.0, 1.0)
        else:
            throttle = np.clip(mass * a / (4.0 * f_brake), -1.0, 0.0)
        return np.array([steer, throttle]) # (2, )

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



def main():
    # basic environment set
    seed: int = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    device: torch.device = torch.device('cuda', index=0)
    dtype: torch.dtype = torch.float64
    nx: int = 4
    nu: int = 2
    nb: int = 3 + 2
    T: int  = 15
    vref: float = 10.0
    yref: float = 0.0
    eps: float = 1e-3
    delta_t: float = 5 * 0.02

    env = create_env(seed)
    obs, info = env.reset()
    ego: DefaultVehicle = env.agent
    L, W = ego.LENGTH, ego.WIDTH

    cost    = MetaDriveCost(nx, nu, nb, T, device, dtype, vref, yref)
    dynamic = MetaDriveDynamic(nx, nu, T, device, dtype, L, delta_t)
    barrier = MetaDriveBarrier(nx, nu, nb, T, device, dtype, L, W, eps)
    umin    = torch.tensor([-5.0, -pi/4], device=device, dtype=dtype)
    umax    = torch.tensor([ 5.0,  pi/4], device=device, dtype=dtype)
    
    # build MPC solver
    mpc     = DiffMPCBF(
        nx         = nx,
        nu         = nu,
        nb         = nb,
        T          = T,
        batch_size = 1,
        cost       = cost,
        dynamic    = dynamic,
        barrier    = barrier,
        umin       = umin,
        umax       = umax,
        dtype      = dtype,
    )
    mpc.to(device)

    # build Trainer
    trainer = Trainer(
        env = env,
        mpc = mpc,
        delta_t = delta_t,
        N = 200,
        num_epoch = 1,
        lr = 5e-4,
        loss_weight = [1.0, 1.0],
        buffer_size = 10,
        update_freq = 40,
        vref = vref,
        yref = yref,
        gamma = 0.2,
        dtype = dtype,
        device = device,
        seed = 53,
    )
    trainer.train()
    # lstot_el, lsply_el, lsdym_el = trainer.eval()
    # print(f'total: {lstot_el}, policy: {lsply_el}, dynamic: {lsdym_el}')


if __name__ == '__main__':
    main()
