from metadrive_parallel.env.config import get_config
from metadrive_parallel.env.transitor import EnvTransitor
from metadrive.envs import MetaDriveEnv
import numpy as np
env=MetaDriveEnv(get_config(200,0,True))
rows=[]
try:
 for seed in (102,179,92,14,106,71,188,20):
  env.reset(seed=seed)
  t=EnvTransitor(env,15,.1,10,3);t.init_object()
  for k in range(180):
   if k>=15 and k%4==0:
    pf,ps,le,ri=t._path_planning(np.zeros((16,2)),np.zeros((16,1)),np.zeros((16,1)),np.zeros((16,1)))
    pos,oy,ln,wi,mask=t._predict_traffic_info(np.zeros((16,3,2)),np.zeros((16,3,1)),np.zeros(3),np.zeros(3),np.zeros(3))
    ego=env.agent
    dist=np.linalg.norm(pos-pf[:,None],axis=-1).min()
    if dist<9:
     rows.append(dict(seed=seed,k=k,dist=dist,x=[*ego.position,ego.heading_theta,ego.speed],pref=pf,psiref=ps,nleft=le,nright=ri,pvc=pos,psivc=oy,lenvc=ln,widvc=wi,maskvc=mask))
   _,_,a,b,_=env.step([0,0])
   if a or b:break
  print(seed,k,len(rows))
finally:env.close()
np.savez('risk.npz',**{key:np.array([r[key] for r in rows]) for key in rows[0]})
