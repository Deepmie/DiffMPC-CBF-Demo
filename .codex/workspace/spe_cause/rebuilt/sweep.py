import sys,os,random,copy
import numpy as np,torch
from math import pi
from diffmpc_cbf_cp import DmcfAdo
from diffmpc_cbf_cp.base import SystemParams
from diffmpc_cbf_cp.utils import np2ts
from metadrive_parallel.env import ParallelEnv,get_config
from metadrive_parallel.system import MetaDriveCost,MetaDriveDynamic,MetaDriveBarrier
from audit import record
def load(name):
 if name in ['full','momentum','tracking','safety','no_m','nohistory','vehicle','road']:name=os.getenv('VARIANT','cold')+'/'+name
 return torch.load(name+'.pt',map_location='cpu',weights_only=True)['state_dict']
def weights(name):
 name=name.split('__')[-1]
 base=load('safe_arrive')
 if name=='repeat' or name.startswith('pert'):return base
 if name.startswith(('in_','out_')):
  x,y=[load('epoch_99'),base] if name.startswith('in_') else [base,load('full')]
  return {n:torch.lerp(x[n],y[n],float(name.split('_')[1])) for n in base}
 if name in ['C','V','R','CV','CR','VR']:
  full=load('full')
  for letter,prefix in zip('CVR',['_cost.','_barrier.vhgm_net.','_barrier.rdgm_net.']):
   if letter in name:base.update({n:v for n,v in full.items() if n.startswith(prefix)})
  return base
 return load(name)
class Many(torch.nn.Module):
 def __init__(self,ls):
  super().__init__();self.ls=torch.nn.ModuleList(ls)
 def forward(self,x):
  return torch.cat([net(x[i:i+1]) for i,net in enumerate(self.ls)])
@torch.no_grad()
def group(env,names):
 B=len(names);random.seed(42);np.random.seed(42);torch.manual_seed(42)
 dev=torch.device('cuda:0');dt=torch.float64
 c=MetaDriveCost(4,2,5,15,10.,dev,dt)
 d=MetaDriveDynamic(4,2,15,4.51,.1,.001,dev,dt)
 b=MetaDriveBarrier(4,2,5,15,2,4.51,1.852,.001,dev,dt)
 lim=torch.tensor([5.,pi/4],device=dev,dtype=dt)
 m=DmcfAdo(4,2,5,15,2,B,c,d,b,-lim,lim,two_order_mode='heading',device=dev,dtype=dt)
 nets=[]
 for name in names:
  m.load_state_dict(weights(name))
  nets.append(copy.deepcopy((c._ctx_net,b.vhgm_net,b.rdgm_net)))
 c._ctx_net,b.vhgm_net,b.rdgm_net=[Many(ls) for ls in zip(*nets)]
 m.eval();m.reset()
 env.reset_async([203]*B);env.recv_step()
 live=list(range(B))
 for k in range(500):
  env.get_transitor_data_async()
  pref,ps,l,r,p,yaw,ln,wi,mask=np2ts(*env.recv_transitor(),device=dev,dtype=dt)
  params=SystemParams(dict(cost={'pref':(pref,0),'psiref':(ps,0),'vref':(10.,None)},barrier={'pvc':(p,0),'psivc':(yaw,0),'lenvc':(ln,0),'widvc':(wi,0),'maskvc':(mask,0),'gamma':(.2,None),'pref':(pref,0),'psiref':(ps,0),'nleft':(l,0),'nright':(r,0)}))
  env.get_ego_state_async();x=m._tensor(env.recv_egostate())
  zz,st=m(x,params);z=zz.view(B,16,m._nv)
  h=b(z[:,:,:4],m.tcon(params['barrier'],'full'))
  env.ctrl2act_async(zz[:,4:6].clone());act=env.recv_ctrl2act()
  env.step_async(act[live],live);ids,_,_,term,trunc,info=env.recv_step()
  done=[]
  for j,i in enumerate(ids):
   record(names[i],k,m,int(i),env,x,z,h,info[j],pref,ps,p,yaw,st,act[i])
   if term[j] or trunc[j]:live.remove(i);done.append(i)
  if not live:break
  if done:env.reset_async([203]*len(done),done);env.recv_step();m.reset(done)
 print('FINISHED',names,flush=True)
if __name__=='__main__':
 import multiprocessing as mp
 if os.getenv('FORK'):
  import metadrive_parallel.env.parallel as pe
  import multiprocessing.resource_tracker as rt
  rt.ensure_running()
  orig=mp.get_context
  pe.mp=type('ctx',(),{'get_context':lambda _:orig('fork')})
 groups=[s.split(',') for s in sys.argv[1:]]
 env=ParallelEnv(len(groups[0]),get_config(1,203,False),2,15,.1,10.,3)
 try:
  for names in groups:
   assert len(names)==len(groups[0])
   group(env,names)
 finally:env.close()
