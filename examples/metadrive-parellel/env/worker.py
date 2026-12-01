from multiprocessing.connection import Connection
from multiprocessing.shared_memory import SharedMemory
from typing import List, Dict, Tuple, cast
import numpy as np

def env_worker(conn: Connection, config: Dict):
    from metadrive import MetaDriveEnv
    env = None
    shms: List[SharedMemory] = list()
    buffers: Dict = dict()

    try:
        env = MetaDriveEnv(config)
        while True:
            cmd, data = conn.recv() # parent --> child

            if cmd == 'reset':
                obs, info = env.reset(seed=data)
                buffers['_obses'][data] = obs
                result = info
            
            elif cmd == 'step':
                action = buffers.get('_actions')[data].copy()
                obs, reward, terminated, truncated, info = env.step(action)
                buffers['_obses'][data] = obs
                buffers['_rewards'][data] = reward
                buffers['_terminateds'][data] = terminated
                buffers['_truncateds'][data] = truncated
                result = info
            
            elif cmd == 'get_spaces':
                result = (env.observation_space, env.action_space)
            
            elif cmd == 'bind_memory':
                data = cast(Dict[str, Tuple], data)
                for name, (shm_name, shape, dtype) in data.items():
                    shm = SharedMemory(name=shm_name)
                    shms.append(shm)
                    buffers[name] = np.ndarray(shape, dtype, buffer=shm.buf)
                result = 'ready'
            
            elif cmd == 'close':
                break
            
            else:
                raise NotImplementedError(cmd)
            conn.send(result) # child --> parent
    
    except EOFError:
        pass

    finally:
        try:
            if env is not None: env.close()
        finally:
            conn.close()


