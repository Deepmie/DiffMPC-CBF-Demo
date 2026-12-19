import multiprocessing as mp
from multiprocessing.connection import Connection
from .env.config import get_config
from .env.worker import env_worker
from .env.parallel import ParallelEnv
from typing import Dict
import numpy as np
from time import sleep

def test_parellel(seed: int = 0):
    T: int = 15
    delta_t: float = 5 * 0.02
    nobs: int = 3
    vref: float = 10.0
    config = get_config(seed)
    env = ParallelEnv(4, config, T, delta_t, vref, nobs)

    try:
        env.reset_async(seed)

        # step
        for _ in range(10):
            result_step = env.recv_step(3)

            if result_step is None:
                continue

            ids, obses, rewards, terminateds, truncateds, info = result_step
            dones = (terminateds | truncateds).flatten()
            done_ids = ids[np.flatnonzero(dones)]
            undone_ids = ids[np.flatnonzero(~dones)]
            # check result
            env.reset_async(seed, done_ids)
            
            # get action from observation
            env.get_transitor_data_async(undone_ids)
            ids, prefs, psirefs, nlefts, nrights, poses, headings, lengths, widths, masks = env.recv_transitor()
            actions_full = np.array([
                [0.0, 0.5],
                [0.0, 0.5],
                [0.0, 0.5],
                [0.0, 0.5],
            ], dtype=np.float32)
            actions = actions_full[undone_ids]
            print(prefs.shape)
            sleep(2.0)

            env.step_async(actions, undone_ids)
            # print(obses.shape)
    finally:
        env.close()

if __name__ == '__main__':
    # main()
    test_parellel()