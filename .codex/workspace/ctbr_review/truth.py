from metadrive_parallel.env.config import get_config
from metadrive_parallel.env.transitor import EnvTransitor
from metadrive.envs import MetaDriveEnv
from stats import load
import numpy as np, json, sys
d=load(sys.argv[1])
env=MetaDriveEnv(get_config(10,201,False))
def snapshot(v):
 return [*list(map(float,v.position)),float(v.heading_theta),float(v.speed),float(v.LENGTH),float(v.WIDTH),v.name]
try:
 env.reset(seed=203)
 f=open(sys.argv[1]+"_truth.jsonl","w")
 for i,act in enumerate(d['act']):
  ego=env.agent
  others=sorted(env.engine.traffic_manager.traffic_vehicles,key=lambda v:np.linalg.norm(np.array(v.position)-ego.position))
  a=snapshot(ego)
  before=list(map(snapshot,others))
  _,_,term,trunc,info=env.step(act)
  b=snapshot(ego)
  after=list(map(snapshot,others))
  f.write(json.dumps(dict(ego=a,others=before,nxt=b,after=after,err=np.linalg.norm(np.array(b[:2])-d['nxt'][i,:2])))+'\n')
  if term or trunc:print(i+1, info);break
finally:env.close()
