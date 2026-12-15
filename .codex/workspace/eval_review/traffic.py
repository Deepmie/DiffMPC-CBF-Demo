from metadrive_parallel.env.config import get_config
from metadrive_parallel.env.transitor import EnvTransitor
from metadrive.envs import MetaDriveEnv
env=MetaDriveEnv(get_config(206,0,True))
try:
 for seed in [102,179,92,14,201,202,203,204,205]:
  env.reset(seed=seed)
  t=EnvTransitor(env,15,.1,10,3)
  t.init_object()
  counts=[]
  for k in range(180):
   real=env.engine.traffic_manager.traffic_vehicles
   if k in (0,1,50,79,125,160) or (len(counts) and counts[-1][1]!=len(real)):
    counts.append((k,len(real),len(set(real)-set(t._traffic))))
   _,_,a,b,_=env.step([0,0])
   if a or b:break
  print('seed',seed,len(t._traffic),counts)
finally:env.close()
