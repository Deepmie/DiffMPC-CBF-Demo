from multiprocessing.connection import Connection
from multiprocessing.shared_memory import SharedMemory
from .transitor import EnvTransitor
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
        vref: float,
        nobs: int,
    ):
    from metadrive import MetaDriveEnv
    from metadrive.component.vehicle.vehicle_type import DefaultVehicle
    env = None
    shms: List[SharedMemory] = list()
    buffers: Dict = dict()

    try:
        env = MetaDriveEnv(config)
        transitor = EnvTransitor(env, T, delta_t, vref, nobs)
        
        while True:
            cmd, data = conn.recv() # parent --> child

            if cmd == 'reset': # data: seed
                '''
                data:
                    - seed [int] env seed
                '''
                obs, info = env.reset(seed=data)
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
                buffers['_obses'][rank] = obs
                buffers['_rewards'][rank] = reward
                buffers['_terminateds'][rank] = terminated
                buffers['_truncateds'][rank] = truncated
                result = dict(info, yellow=bool(env.agent.on_yellow_continuous_line),
                              white=bool(env.agent.on_white_continuous_line),
                              on_lane=bool(env.agent.on_lane), sidewalk=bool(env.agent.crash_sidewalk))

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
                pos     = buffers['_poses'][rank]
                heading = buffers['_headings'][rank]
                length  = buffers['_lengths'][rank]
                width   = buffers['_widths'][rank]
                mask    = buffers['_masks'][rank]
                
                pref, psiref, nleft, nright = transitor._path_planning(pref, psiref, nleft, nright)
                pos, heading, length, width, mask = transitor._predict_traffic_info(pos, heading, length, width, mask)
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
                s_max = np.deg2rad(float(ego.max_steering))
                steer = np.clip(delta / s_max, -1.0, 1.0)
                if a >= 0.0:
                    throttle = np.clip(mass * a / (4.0 * f_engine), 0.0, 1.0)
                else:
                    # Non-reversing Bullet brake input is impulse per physics tick.
                    # Preserve the existing mapping for reverse-enabled vehicles.
                    physics_dt = 1.0 if ego.enable_reverse else float(env.config['physics_world_step_size'])
                    throttle = np.clip(mass * a * physics_dt / (4.0 * f_brake), -1.0, 0.0)
                buffers['_actions_ctrl'][rank] = np.array([steer, throttle]) # (2, )

            elif cmd == 'render':
                data = cast(Dict, data)
                result = env.render(**data)
                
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


