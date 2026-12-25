from multiprocessing.connection import Connection
from multiprocessing.shared_memory import SharedMemory
from .transitor import EnvTransitor
from .utils import *
from typing import List, Dict, Tuple, cast
import numpy as np
from numpy import ndarray
import traceback

def env_worker(
        conn: Connection,
        rank: int,
        config: Dict,
        T: int,
        delta_t: float,
        vrefv: float,
        nobs: int,
        arefv: float,
        seed: int,
    ):
    from metadrive import MetaDriveEnv
    from metadrive.component.vehicle.vehicle_type import DefaultVehicle
    env = None
    shms: List[SharedMemory] = list()
    buffers: Dict = dict()

    try:
        env = MetaDriveEnv(config)
        transitor = EnvTransitor(env, T, delta_t, vrefv, nobs, arefv)
        
        while True:
            cmd, data = conn.recv() # parent --> child

            if cmd == 'reset':
                # full reconstruct env
                if env is not None: env.close()
                env = MetaDriveEnv(config)
                transitor = EnvTransitor(env, T, delta_t, vrefv, nobs, arefv)
                obs, info = env.reset(seed=seed)
                buffers['_obses'][rank] = obs
                buffers['_rewards'][rank] = 0.0
                buffers['_terminateds'][rank] = False
                buffers['_truncateds'][rank] = False
                transitor.init_object()
                result = info
            
            elif cmd == 'step':
                '''
                data: None
                '''
                action = buffers.get('_actions')[rank].copy()
                obs, reward, terminated, truncated, info = env.step(action)
                ego = env.agent
                info.update(actual=[*map(float,ego.position),float(ego.heading_theta),float(ego.speed)],yellow=bool(ego.on_yellow_continuous_line),white=bool(ego.on_white_continuous_line),sidewalk=bool(ego.crash_sidewalk),onlane=bool(ego.on_lane),lane=str(ego.lane.index))
                buffers['_obses'][rank] = obs
                buffers['_rewards'][rank] = reward
                buffers['_terminateds'][rank] = terminated
                buffers['_truncateds'][rank] = truncated
                result = info
            
            elif cmd == 'get_spaces':
                '''
                data: None
                '''
                result = (env.observation_space, env.action_space)

            elif cmd == 'get_transitor_data':
                '''
                data: None
                '''
                pref    = buffers['_prefs'][rank]
                psiref  = buffers['_psirefs'][rank]
                nleft   = buffers['_nlefts'][rank]
                nright  = buffers['_nrights'][rank]
                vref    = buffers['_vrefs'][rank]
                pos     = buffers['_poses'][rank]
                heading = buffers['_headings'][rank]
                length  = buffers['_lengths'][rank]
                width   = buffers['_widths'][rank]
                mask    = buffers['_masks'][rank]
                vid     = buffers['_vids'][rank]
                
                pref, psiref, nleft, nright, vref = transitor._path_planning(pref, psiref, nleft, nright, vref)
                pos, heading, length, width, mask = transitor._predict_traffic_info(pos, heading, length, width, mask, vid)
                result = 'ready'

            elif cmd == 'get_ego_state':
                '''
                data: None
                '''
                ego: DefaultVehicle = env.agent
                buffers['_ego_states'][rank] = np.array([ego.position[0], ego.position[1], ego.heading_theta, ego.speed])

            elif cmd == 'ctrl2act':
                '''
                data: controls
                '''
                ego: DefaultVehicle = env.agent
                control: ndarray = buffers['_controls'][rank]
                a, delta = control
                mass = ego.MASS
                f_engine: float = ego.config['max_engine_force']
                f_brake: float = ego.config['max_brake_force']
                physics_dt = float(env.config["physics_world_step_size"])
                s_max = np.deg2rad(float(ego.max_steering))
                steer = np.clip(delta / s_max, -1.0, 1.0)
                if a >= 0.0:
                    throttle = np.clip(mass * a / (4.0 * f_engine), 0.0, 1.0)
                else:
                    throttle = np.clip(mass * a * physics_dt / (4.0 * f_brake), -1.0, 0.0)
                buffers['_actions_ctrl'][rank] = np.array([steer, throttle]) # (2, )

            elif cmd == 'render':
                data = cast(Dict, data)
                # result = env.render(**data)
                result = mark_cbf_vehicles(env.render(**data), env, transitor)
                
            elif cmd == 'bind_memory':
                '''
                data:
                    - spec: Dict[str, Tuple]
                      spec item: {'name1': (shm_name, shape, dtype), ...}
                '''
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
            conn.send(('ok', result)) # child --> parent

    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass

    except Exception:
        try:
            conn.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass

    finally:
        try:
            if env is not None: env.close()
        finally:
            buffers.clear() # clear shared memory

            try:
                for shm in shms:
                    shm.close()
            finally:
                conn.close()


