import numpy as np
from metadrive_parallel.env.config import get_config
from metadrive_parallel.env.control import acceleration_to_action
from metadrive.envs import MetaDriveEnv
config=get_config(200,0,False)
config.update(traffic_density=0)
env=MetaDriveEnv(config)
try:
 for seed in (102,92,14):
  for cmd in [-5.,-3.,-1.,-.1,0.,1.,2.,2.65,5.]:
   env.reset(seed=seed)
   for _ in range(26):env.step([0,1])
   v=env.agent
   u=acceleration_to_action(cmd,v.MASS,v.config['max_engine_force'],v.config['max_brake_force'],env.config['physics_world_step_size'])
   x0=v.speed
   env.step([0,u])
   x1=v.speed
   env.step([0,u])
   print('CAL',seed,cmd,round(float(u),5),round(x0,3),round((x1-x0)/.1,3),round((v.speed-x1)/.1,3))
finally:env.close()
