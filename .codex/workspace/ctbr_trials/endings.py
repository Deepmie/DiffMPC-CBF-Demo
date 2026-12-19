from metadrive_parallel.env.config import get_config
from metadrive.envs import MetaDriveEnv
from metadrive_parallel.env.control import acceleration_to_action
import numpy as np,sys,json
env=MetaDriveEnv(get_config(8,201,False))
try:
 for file in sys.argv[1:]:
  rows=list(map(json.loads,open(file+'.jsonl')))
  for seed in sorted({r['seed'] for r in rows}):
   steps=[r for r in rows if r['seed']==seed]
   env.reset(seed=seed)
   v=env.agent
   error=0
   for i,r in enumerate(steps):
    a,delta=np.asarray(r['u'],dtype=np.float32)
    factor=env.config['physics_world_step_size'] if file in ['calibrated','limits'] else 1
    u=acceleration_to_action(a,v.MASS,v.config['max_engine_force'],v.config['max_brake_force'],factor)
    action=np.array([np.clip(delta/np.deg2rad(float(v.max_steering)),-1.,1.),u],dtype=np.float32)
    _,_,term,trunc,info=env.step(action)
    error=max(error,abs(v.speed-r['info']['velocity']))
    if term or trunc:break
   print('END',file,seed,'step',i+1,'maxspeederr',round(error,6),'out',info['out_of_road'],'lane',v.on_lane,'yellow',v.on_yellow_continuous_line,'white',v.on_white_continuous_line,'sidewalk',v.crash_sidewalk,'crash',info['crash_vehicle'],'success',info['arrive_dest'])
finally:env.close()
