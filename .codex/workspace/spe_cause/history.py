from metadrive_parallel.env.config import get_config
from metadrive import MetaDriveEnv
import numpy as np,json,sys
r=list(map(json.loads,open('base.jsonl')))
env=MetaDriveEnv(get_config(1,203,False))
try:
 for run in range(int(sys.argv[1])):
  env.reset(seed=203)
  for k,row in enumerate(r):
   if k in [0,21,68,113,119]:
    a=env.agent
    vs=sorted(env.engine.traffic_manager.traffic_vehicles,key=lambda v:np.linalg.norm(v.position-a.position))
    print(run,k,*np.round([*a.position,a.heading_theta,a.speed],6),[np.round([*v.position,v.speed,v.LENGTH],5).tolist() for v in vs[:3]])
   _,_,d,t,i=env.step(row['act'])
   if d or t:break
finally:env.close()
