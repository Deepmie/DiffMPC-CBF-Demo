from unittest.mock import Mock
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from metadrive_parallel.main import MetaDriveCost, MetaDriveDynamic, MetaDriveBarrier, ParallelDiffMPCBF, Trainer

dev, dt = torch.device('cpu'), torch.double
torch.manual_seed(42)
cost=MetaDriveCost(4,2,5,4,2,10.,dev,dt)
dyn=MetaDriveDynamic(4,2,4,4.51,.1,.001,dev,dt)
bar=MetaDriveBarrier(4,2,5,4,2,2,4.51,1.852,.001,dev,dt)
limit=torch.tensor([5.,.785],dtype=dt)
env=Mock()
done=np.zeros(2,dtype=bool)
env.recv_step.return_value=(np.arange(2),None,None,done,done,None)
pref=np.zeros((2,5,2));pref[...,0]=np.arange(5)
psi=np.zeros((2,5,1));obs=np.zeros((2,3))
env.recv_transitor.return_value=(pref,psi,psi+3.5,psi+3.5,np.zeros((2,5,3,2)),np.zeros((2,5,3,1)),obs,obs,obs)
env.recv_egostate.return_value=np.array([[0.,0.,0.,8.]]*2)
for name,extra in [('empty',dict(max_iter_nums=1)),('multi',dict(qp_config=((1e-6,40),(1e-7,50))))]:
 mpc=ParallelDiffMPCBF(4,2,5,4,2,2,cost,dyn,bar,-limit,limit,dtype=dt,**extra)
 with TemporaryDirectory(dir='.') as d:
  t=Trainer(env,mpc,.1,2,2,1,.0005,[1.,1.],2,2,10.,.2,dt,dev,42,d+'/train.txt',d+'/exp')
  try: print(name,t.train(),Path(d+'/train.txt').read_text().splitlines()[-1])
  except Exception as e: import traceback; traceback.print_exc(); print(name,mpc._status.tolist(),type(e).__name__,str(e))
  finally: t._writer.close()
