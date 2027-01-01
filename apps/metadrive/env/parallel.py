import multiprocessing as mp
from multiprocessing.connection import wait, Connection
from multiprocessing.context import SpawnProcess
from multiprocessing.shared_memory import SharedMemory
from .worker import env_worker
from typing import Dict, List, Tuple, Optional, Set, Union
from copy import deepcopy
import numpy as np
from numpy import ndarray
import torch
from torch import Tensor

class ParallelEnv:
    def __init__(
        self,
        num: int, # worker nums
        config: Dict, # metadrive env config
        nx: int,
        nu: int, # control dim
        T: int, # predict range
        delta_t: float, # time step
        vref: float,
        nobs: int,
        aref: float,
        seeds: List[int],
    ):
        self._num = num
        self._nx = nx
        self._nu = nu
        self._T = T
        self._delta_t = delta_t
        self._vref = vref
        self._nobs = nobs
        self._aref = aref
        self._processes: List[SpawnProcess] = list()
        self._conns: List[Connection] = list()
        self._shms: List[SharedMemory] = list()
        self._specs: Dict[Tuple]= dict()
        self._pending: Dict = {}
        self._stopping: Dict = dict()
        self._env_ids: Optional[List[int]] = None
        
        # init context
        self._ctx = mp.get_context('spawn')
        
        # create subprocess
        assert len(seeds) == num, 'seeds num == processes num.'
        for rank in range(num):
            parcon, childcon = self._ctx.Pipe()
            process = self._ctx.Process(
                target = env_worker,
                args = (
                    childcon,
                    rank,
                    deepcopy(config),
                    T,
                    delta_t,
                    vref,
                    nobs,
                    aref,
                    seeds[rank],
                ),
            )
            process.start(); childcon.close()
            # add in manager
            self._processes.append(process)
            self._conns.append(parcon)
        
        self._conn_to_id: Dict[Connection, int] = dict(zip(self._conns, list(range(num))))
        self._prepare_dim()
        self._init_shared_memory()
        self._bind_memory()

    def reset_async(self, env_ids: Optional[List[int]]=None) -> None:
        if env_ids is None: env_ids = list(range(self._num))

        if not self._pending.keys().isdisjoint(env_ids): # env not take the last action
            raise RuntimeError('Some workers are busy.')
        
        for j, i in enumerate(env_ids):
            self._conns[i].send(('reset', None))
            self._pending[i] = 'reset'

    def step_async(self, actions: ndarray, env_ids: Optional[List[int]]=None) -> None:
        if env_ids is None: env_ids = list(range(self._num))

        if not self._pending.keys().isdisjoint(env_ids): # env not take the last action
            raise RuntimeError('Some workers are busy.')

        for j, i in enumerate(env_ids):
            self._actions[i] = actions[j]
            self._conns[i].send(('step', None))
            self._pending[i] = 'step'

    def get_idm_ctrl_async(self, env_ids: Optional[List[int]] = None):
        if env_ids is None: env_ids = list(range(self._num))
        
        if not self._pending.keys().isdisjoint(env_ids):
            raise RuntimeError('Some workers are busy.')
        
        for j, i in enumerate(env_ids):
            self._conns[i].send(('get_idm_ctrl', None))
            self._pending[i] = 'get_idm_ctrl'

    def get_transitor_data_async(self, env_ids: Optional[List[int]]=None):
        if env_ids is None: env_ids = list(range(self._num))

        if not self._pending.keys().isdisjoint(env_ids): # env not take the last action
            raise RuntimeError('Some workers are busy.')

        for j, i in enumerate(env_ids):
            self._conns[i].send(('get_transitor_data', None))
            self._pending[i] = 'get_transitor_data'

    def get_ego_state_async(self, env_ids: Optional[List[int]]=None):
        if env_ids is None: env_ids = list(range(self._num))

        if not self._pending.keys().isdisjoint(env_ids): # env not take the last action
            raise RuntimeError('Some workers are busy.')

        for j, i in enumerate(env_ids):
            self._conns[i].send(('get_ego_state', None))
            self._pending[i] = 'get_ego_state'

    def ctrl2act_async(self, controls: Union[ndarray, Tensor], env_ids: Optional[List[int]]=None):
        _controls = controls.cpu().detach().numpy() if torch.is_tensor(controls) else controls
        if env_ids is None: env_ids = list(range(self._num))

        if not self._pending.keys().isdisjoint(env_ids): # env not take the last action
            raise RuntimeError('Some workers are busy.')

        for j, i in enumerate(env_ids):
            self._controls[i] = _controls[j]
            self._conns[i].send(('ctrl2act', None))
            self._pending[i] = 'ctrl2act'

    def act2ctrl_async(self, env_ids: Optional[List[int]]=None):
        if env_ids is None: env_ids = list(range(self._num))

        if not self._pending.keys().isdisjoint(env_ids): # env not take the last action
            raise RuntimeError('Some workers are busy.')

        for j, i in enumerate(env_ids):
            self._conns[i].send(('act2ctrl', None))
            self._pending[i] = 'act2ctrl'

    def render(self, config: Dict, env_ids: Optional[List[int]]=None):
        if env_ids is None: env_ids = list(range(self._num))

        if not self._pending.keys().isdisjoint(env_ids): # env not take the last action
            raise RuntimeError('Some workers are busy.')

        for j, i in enumerate(env_ids):
            self._conns[i].send(('render', config))
            self._pending[i] = 'render'

    def recv_step(self, min_ready: Optional[int]=None, timeout: Optional[float] = None) -> Optional[Tuple[ndarray, ndarray, ndarray, ndarray, ndarray, List]]:        
        env_ids: List[int] = list()
        infos: List[Dict] = list()
        waiting: Set[Connection] = {self._conns[i] for i in self._pending.keys() if (self._pending[i] == 'step' or self._pending[i] == 'reset')}
        ready_conns: List[Connection] = list()
        
        while waiting if min_ready is None else len(ready_conns) < min_ready:
            ready = wait(list(waiting), timeout=timeout)
            if not ready: break
            ready_conns.extend(ready)
            waiting.difference_update(ready)

        for conn in ready_conns:
            i = self._conn_to_id[conn]
            status, info = conn.recv()
            if status == 'error': raise RuntimeError(f'[rank{i}] {info}')
            
            infos.append(info)
            env_ids.append(i)
            del self._pending[i]

        infos = [info for _, info in sorted(zip(env_ids, infos), key=lambda x: x[0])]
        env_ids.sort() # small -> big
        return np.asarray(env_ids, dtype=np.int64), self._obses[env_ids], self._rewards[env_ids], self._terminateds[env_ids], self._truncateds[env_ids], infos

    def recv_idm_ctrl(self, timeout: Optional[float] = None):        
        env_ids: List[int] = list()
        infos: List[Dict] = list()
        waiting: Set[Connection] = {self._conns[i] for i in self._pending.keys() if self._pending[i] == 'get_idm_ctrl'}
        ready_conns: List[Connection] = list()
        
        while waiting:
            ready = wait(list(waiting), timeout=timeout)
            if not ready: break
            ready_conns.extend(ready)
            waiting.difference_update(ready)

        for conn in ready_conns:
            i = self._conn_to_id[conn]
            status, info = conn.recv()
            if status == 'error': raise RuntimeError(f'[rank{i}] {info}')
            
            infos.append(info)
            env_ids.append(i)
            del self._pending[i]

        env_ids.sort() # small -> big
        return self._controls.copy()[env_ids]

    def recv_transitor(self, timeout: Optional[float] = None) -> Optional[Tuple[ndarray, ndarray, ndarray, ndarray, ndarray, ndarray, ndarray, ndarray, ndarray]]:
        env_ids: List[int] = list()
        infos: List[Dict] = list()
        waiting: Set[Connection] = {self._conns[i] for i in self._pending.keys() if self._pending[i] == 'get_transitor_data'}
        ready_conns: List[Connection] = list()

        while waiting:
            ready = wait(list(waiting), timeout=timeout)
            if not ready: break
            ready_conns.extend(ready)
            waiting.difference_update(ready)

        for conn in ready_conns:
            i = self._conn_to_id[conn]
            status, info = conn.recv()
            if status == 'error': raise RuntimeError(f'[rank{i}] {info}')
            
            infos.append(info)
            env_ids.append(i)
            del self._pending[i]

        env_ids.sort()
        return self._prefs.copy()[env_ids], self._psirefs.copy()[env_ids], self._nlefts.copy()[env_ids], self._nrights.copy()[env_ids], self._vrefs.copy()[env_ids], \
        self._poses.copy()[env_ids], self._headings.copy()[env_ids], self._lengths.copy()[env_ids], self._widths.copy()[env_ids], self._masks.copy()[env_ids]

    def recv_egostate(self, timeout: Optional[float] = None) -> Optional[Tuple[ndarray]]:        
        env_ids: List[int] = list()
        infos: List[Dict] = list()
        waiting: Set[Connection] = {self._conns[i] for i in self._pending.keys() if self._pending[i] == 'get_ego_state'}
        ready_conns: List[Connection] = list()

        while waiting:
            ready = wait(list(waiting), timeout=timeout)
            if not ready: break
            ready_conns.extend(ready)
            waiting.difference_update(ready)

        for conn in ready_conns:
            i = self._conn_to_id[conn]
            status, info = conn.recv()
            if status == 'error': raise RuntimeError(f'[rank{i}] {info}')
            
            infos.append(info)
            env_ids.append(i)
            del self._pending[i]

        env_ids.sort()
        return self._ego_states.copy()[env_ids]

    def recv_ctrl2act(self, timeout: Optional[float] = None) -> Optional[Tuple[ndarray]]:        
        env_ids: List[int] = list()
        infos: List[Dict] = list()
        waiting: Set[Connection] = {self._conns[i] for i in self._pending.keys() if self._pending[i] == 'ctrl2act'}
        ready_conns: List[Connection] = list()

        while waiting:
            ready = wait(list(waiting), timeout=timeout)
            if not ready: break
            ready_conns.extend(ready)
            waiting.difference_update(ready)

        for conn in ready_conns:
            i = self._conn_to_id[conn]
            status, info = conn.recv()
            if status == 'error': raise RuntimeError(f'[rank{i}] {info}')
            
            infos.append(info)
            env_ids.append(i)
            del self._pending[i]

        env_ids.sort()
        return self._actions_ctrl.copy()[env_ids]

    def recv_act2ctrl(self, timeout: Optional[float] = None) -> Optional[Tuple[ndarray]]:
        env_ids: List[int] = list()
        infos: List[Dict] = list()
        waiting: Set[Connection] = {self._conns[i] for i in self._pending.keys() if self._pending[i] == 'act2ctrl'}
        ready_conns: List[Connection] = list()

        while waiting:
            ready = wait(list(waiting), timeout=timeout)
            if not ready: break
            ready_conns.extend(ready)
            waiting.difference_update(ready)

        for conn in ready_conns:
            i = self._conn_to_id[conn]
            status, info = conn.recv()
            if status == 'error': raise RuntimeError(f'[rank{i}] {info}')

            infos.append(info)
            env_ids.append(i)
            del self._pending[i]

        env_ids.sort()
        return self._controls.copy()[env_ids]

    def recv_render(self, timeout: Optional[float] = None) -> Optional[List[ndarray]]:
        env_ids: List[int] = list()
        pairs: List[Tuple[int, ndarray]] = list()
        waiting: Set[Connection] = {self._conns[i] for i in self._pending.keys() if self._pending[i] == 'render'}
        ready_conns: List[Connection] = list()

        while waiting:
            ready = wait(list(waiting), timeout=timeout)
            if not ready: break
            ready_conns.extend(ready)
            waiting.difference_update(ready)

        for conn in ready_conns:
            i = self._conn_to_id[conn]
            status, frame = conn.recv()
            if status == 'error': raise RuntimeError(f'[rank{i}] {frame}')
            
            pairs.append((i, frame))
            del self._pending[i]

        pairs.sort(key=lambda x: x[0])
        env_ids = [i for i, _ in pairs]
        frames = [frame for _, frame in pairs]
        return frames
    
    def close(self, timeout: int=5):
        for conn, process in zip(self._conns, self._processes):
            try:
                if process.is_alive():
                    conn.send(('close', None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        
        for conn, process in zip(self._conns, self._processes):
            process.join(timeout=timeout)

            if process.is_alive():
                process.terminate()
                process.join()
            
            conn.close()

        for name in self._specs:
            delattr(self, name)

        for shm in self._shms:
            try:
                shm.close()
            finally:
                shm.unlink()

        self._shms.clear()
    
    def _prepare_dim(self):
        conn = self._conns[0]
        conn.send(('get_spaces', None))
        
        status, result = conn.recv()

        if status == 'error':
            raise Exception(f'{result}')

        obs_space, action_space = result
        self._obs_shape    = obs_space.shape
        self._obs_dtype    = obs_space.dtype
        self._action_shape = action_space.shape
        self._action_dtype = action_space.dtype

    def _bind_memory(self):
        for conn in self._conns:
            conn.send(('bind_memory', self._specs))

        for conn in self._conns:
            status, result = conn.recv()
            if status != 'ok' or result != 'ready':
                raise RuntimeError(result)

    def _init_shared_memory(self):
        # basic
        self._obses: ndarray
        self._actions: ndarray
        self._rewards: ndarray
        self._terminateds: ndarray
        self._truncateds: ndarray
        # path planning
        self._prefs: ndarray
        self._psirefs: ndarray
        self._nlefts: ndarray
        self._nrights: ndarray
        self._vrefs: ndarray
        # predict traffic info
        self._poses: ndarray
        self._headings: ndarray
        self._lengths: ndarray
        self._widths: ndarray
        self._masks: ndarray
        self._vids: ndarray
        self._ego_states: ndarray
        # actions
        self._controls: ndarray
        self._actions_ctrl: ndarray

        specs = {
            # basic
            '_obses':       ((self._num, *self._obs_shape), self._obs_dtype),
            '_actions':     ((self._num, *self._action_shape), self._action_dtype),
            '_rewards':     ((self._num, 1), np.float32),
            '_terminateds': ((self._num, 1), np.bool_),
            '_truncateds':  ((self._num, 1), np.bool_),

            # path planning
            '_prefs':       ((self._num, self._T+1, 2), np.float32),
            '_psirefs':     ((self._num, self._T+1, 1), np.float32),
            '_nlefts':      ((self._num, self._T+1, 1), np.float32),
            '_nrights':     ((self._num, self._T+1, 1), np.float32),
            '_vrefs':       ((self._num, self._T+1, 1), np.float32),

            # predict traffic info
            '_poses':        ((self._num, self._T+1, self._nobs, 2), np.float32),
            '_headings':     ((self._num, self._T+1, self._nobs, 1), np.float32),
            '_lengths':      ((self._num, self._nobs), np.float32),
            '_widths':       ((self._num, self._nobs), np.float32),
            '_masks':        ((self._num, self._nobs), np.float32),
            '_vids':         ((self._num, self._nobs), np.dtype('<U80')),

            # ego state
            '_ego_states':   ((self._num, self._nx-1), np.float32),

            # actions
            '_controls':     ((self._num, self._nu), np.float32),
            '_actions_ctrl': ((self._num, *self._action_shape), np.float32),
        }

        for name, (shape, dtype) in specs.items():
            array, spec = self._create_shared_array(shape, dtype)
            setattr(self, name, array)
            self._specs[name] = spec
    
    def _create_shared_array(self, shape: Tuple[int], dtype: np.dtype) -> Tuple[ndarray, Tuple]:
        dtype = np.dtype(dtype)
        shm = SharedMemory(create=True, size=int(np.prod(shape)) * dtype.itemsize)
        array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        array.fill(0)
        self._shms.append(shm)
        spec = (shm.name, shape, dtype)
        return array, spec

    @property
    def num(self) -> int:
        return self._num