import json
import numpy as np
import torch
from drive.env import ParallelEnv,get_config
def play(epoch):
 env=ParallelEnv(1,get_config(1,203,False),2,15,.1,10.,3,2.5)
 try:
  env.reset_async([203])
  env.recv_step(1)
  with open('old'+epoch+'.jsonl','w') as out:
   old=list(map(json.loads,open('../arrival_audit/spe'+epoch+'.jsonl')))
   for rec in old:
    env.get_transitor_data_async()
    env.recv_transitor()
    env.ctrl2act_async(torch.tensor([rec['u']],dtype=torch.float64))
    act=env.recv_ctrl2act()
    env.step_async(act)
    _,_,_,te,tr,info=env.recv_step()
    d=info[0]
    row={**rec,**{k:d[k] for k in ('before','after','actual','lane','yellow')},'act':act[0].tolist(),'diff':float(np.max(np.abs(np.asarray(d['actual'])-rec['actual'])))}
    print(json.dumps(row),file=out)
    if (te|tr).item():break
  print(epoch,rec['k'],d['route_completion'],d['arrive_dest'],d['crash'],d['out_of_road'],max(r['diff'] for r in map(json.loads,open('old'+epoch+'.jsonl'))))
 finally:env.close()
if __name__=='__main__':
 play('122')
 play('10')
