import multiprocessing as mp
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from multiprocessing.shared_memory import SharedMemory
from .worker import env_worker
from typing import Dict, List, Tuple, Optional
from copy import deepcopy
import numpy as np
from numpy import ndarray

class ParallelEnv:
    def __init__(
        self,
        num: int, # worker nums
        config: Dict, # metadrive env config
    ):
        self._num = num
        self._processes: List[SpawnProcess] = list()
        self._conns: List[Connection] = list()
        self._shms: List[SharedMemory] = list()
        self._specs: Dict[Tuple]= dict()

        # init context
        self._ctx = mp.get_context('spawn')
        
        # create subprocess
        for _ in range(num):
            parcon, childcon = self._ctx.Pipe()
            process = self._ctx.Process(
                target=env_worker,
                args=(childcon, deepcopy(config)),
            )
            process.start(); childcon.close()
            # add in manager
            self._processes.append(process)
            self._conns.append(parcon)

        self._prepare_dim()
        self._init_shared_memory()
        self._bind_memory()

    def reset(self, seed: int, env_ids: Optional[List[int]] = None) -> Tuple[ndarray, List[Dict]]:
        infos: List[Dict] = list()
        if env_ids is None: env_ids = list(range(self._num))

        for i in env_ids:
            self._conns[i].send(('reset', seed))

        for i in env_ids:
            obs, info = self._conns[i].recv()
            self.obses[i] = obs
            self.rewards[i] = 0.0
            self.terminateds[i] = False
            self.truncateds[i] = False
            infos.append(info)
        return self.obses[env_ids], deepcopy(infos)

    def step(self, actions: ndarray) -> Tuple[ndarray, ndarray, ndarray, ndarray, List[Dict]]: # (nenv, action_dim)
        infos: List[Dict] = list()
        for i, conn in enumerate(self._conns):
            conn.send(('step', i))

        for i, conn in enumerate(self._conns):
            info = conn.recv()
            infos.append(info)

    def close(self, timeout: int=5):
        try:
            for conn, process in zip(self._conns, self._processes):
                if process.is_alive():
                    conn.send(('close', None))

        except (BrokenPipeError, EOFError, OSError):
            pass
        
        finally:
            for conn, process in zip(self._conns, self._processes):
                conn.close()
                process.join(timeout=timeout)

                if process.is_alive():
                    process.terminate()
                    process.join()
    
    def _prepare_dim(self):
        conn = self._conns[0]
        conn.send(('get_spaces', None))
        
        obs_space, action_space = conn.recv()
        self._obs_shape    = obs_space.shape
        self._obs_dtype    = obs_space.dtype
        self._action_shape = action_space.shape
        self._action_dtype = action_space.dtype

    def _bind_memory(self):
        for conn in self._conns:
            conn.send(('bind_memory', self._specs))

        for conn in self._conns:
            conn.recv()

    def _init_shared_memory(self):
        self._obses: ndarray
        self._rewards: ndarray
        self._terminateds: ndarray
        self._truncateds: ndarray

        specs = {
            '_obses':       ((self._num, *self._obs_shape), self._obs_dtype),
            '_actions':     ((self._num, *self._action_shape), self._action_dtype),
            '_rewards':     ((self._num, 1), np.float32),
            '_terminateds': ((self._num, 1), np.bool_),
            '_truncateds':  ((self._num, 1), np.bool_),
        }

        for name, (shape, dtype) in specs.items():
            array, spec = self._create_shared_array(shape, dtype)
            setattr(self, name, array)
            self._spec[name] = spec

    def _create_shared_array(self, shape: Tuple[int], dtype: np.dtype) -> Tuple[ndarray, Tuple]:
        shm = SharedMemory(create=True, size=int(np.prod(shape)) * dtype.itemsize)
        array = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        array.fill(0)
        self._shms.append(shm)
        spec = (shm.name, shape, dtype)
        return array, spec