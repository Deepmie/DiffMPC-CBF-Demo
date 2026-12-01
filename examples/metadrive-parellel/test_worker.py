import multiprocessing as mp
from multiprocessing.connection import Connection
from env.config import get_config
from env.worker import env_worker
from env.parallel import ParellelEnv
from typing import Dict
import numpy as np

def main(seed: int = 0):
    ctx = mp.get_context('spawn')
    parent_conn, child_conn = ctx.Pipe()
    config = get_config(seed)
    
    process = ctx.Process(
        target = env_worker,
        args = (child_conn, config),
    )

    process.start()
    child_conn.close()

    try:
        parent_conn.send(('reset', 0)) # parent --> child
        obs, info = parent_conn.recv()
        
        print(info)

        action = np.array([0.0, 0.5], dtype=np.float32)
        for i in range(100):
            parent_conn.send(('step', action)) # parent --> child
            obs, reward, terminated, truncated, info = parent_conn.recv()
            print(i, reward)

            if terminated or truncated:
                parent_conn.send(('reset', None))
                obs, info = parent_conn.recv()
    finally:
        try:
            if process.is_alive(): parent_conn.send(('close', None))
        finally:
            parent_conn.close()
            process.join(timeout=5)

            if process.is_alive():
                process.terminate()
                process.join()


def test_parellel(seed: int = 0):
    config = get_config(seed)
    env = ParellelEnv(4, config)

    actions = np.array([
        [0.0, 0.5],
        [0.0, 0.5],
        [0.0, 0.5],
        [0.0, 0.5],
    ], dtype=np.float32)

    try:
        obs, info = env.reset(seed)
        obs, reward, terminated, truncated, info = env.step(actions)

        print(obs.shape)
    finally:
        env.close()

if __name__ == '__main__':
    # main()
    test_parellel()