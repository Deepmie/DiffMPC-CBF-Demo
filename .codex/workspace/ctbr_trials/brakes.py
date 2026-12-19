from metadrive_parallel.env.config import get_config
from metadrive.envs import MetaDriveEnv
import numpy as np
config=get_config(200,0,False)
config.update(traffic_density=0)
env=MetaDriveEnv(config)
try:
 for cmd in [-.01,-.03,-.05,-.1,-.2,-.4,-.6,-1.,-2.,-3.,-5.,0.,1.,2.,3.,5.]:
  env.reset(seed=102)
  for _ in range(26):env.step([0,1])
  v=env.agent
  f=v.config['max_engine_force' if cmd>=0 else 'max_brake_force']
  u=np.clip(v.MASS*cmd/(4*f),-1.,1.)
  x0=v.speed
  env.step([0,u])
  x1=v.speed
  env.step([0,u])
  print('CAL',cmd,round(float(u),5),round(x0,3),round((x1-x0)/.1,3), round((v.speed-x1)/.1,3))
finally:env.close()
