from pathlib import Path
import sys,json,random,os
import numpy as np
import torch
from math import pi
from drive.system import MetaDriveCost,MetaDriveBarrier,MetaDriveDynamic
from drive.env import ParallelEnv,get_config
from diffmpc_cbf_cp import DmcfAdo,SystemParams,SQPStatus

def run(epoch,tag):
 random.seed(42)
 np.random.seed(42)
 torch.manual_seed(42)
 dev=torch.device('cuda',0)
 dt=torch.float64
 config=get_config(1,203,False)
 vref=float(os.getenv('SPEED',10))
 if 'EMPTY' in os.environ:config['traffic_density']=0.
 env=ParallelEnv(1,config,2,15,.1,vref,3,float(os.getenv("AREF",2.5)))
 try:
  cost=MetaDriveCost(4,2,5,15,10.,dev,dt)
  dyn=MetaDriveDynamic(4,2,15,2.46894,1.4166,.1,.55,.001,dev,dt)
  bar=MetaDriveBarrier(4,2,5,15,2,4.515,1.852,.001,dev,dt)
  lo=torch.tensor([-5.,-40*pi/180],device=dev,dtype=dt)
  hi=torch.tensor([2.8,40*pi/180],device=dev,dtype=dt)
  m=DmcfAdo(4,2,5,15,2,1,cost,dyn,bar,lo,hi,two_order_mode='heading',device=dev,dtype=dt)
  dyn.requires_grad_(False)
  m.train()
  folder=Path('../../../log/ct-br-spe/ckpt')
  ck=torch.load(folder/f'epoch_{epoch}.pt',map_location='cpu',weights_only=True)
  m.load_state_dict(ck['state_dict'])
  if 'COST_EPOCH' in os.environ:
   other=torch.load(folder/('epoch_'+os.environ['COST_EPOCH']+'.pt'),map_location='cpu',weights_only=True)['state_dict']
   cost.load_state_dict({k[6:]:v for k,v in other.items() if k.startswith('_cost.')})
  print('recorded',ck['metrics'],ck['eval_loss'])
  m.reset()
  env.reset_async([203])
  env.recv_step(1)
  parts=[]
  with open(tag+'.jsonl','w',buffering=1) as output,torch.set_grad_enabled('GRAD' in os.environ):
   for k in range(500):
    env.get_transitor_data_async()
    pref,psi,l,r,v,p,h,length,width,mask=map(m._tensor,env.recv_transitor())
    par=SystemParams({'cost':{'pref':(pref,0),'psiref':(psi,0),'vref':(v,0)},
        'barrier':{'pvc':(p,0),'psivc':(h,0),'lenvc':(length,0),'widvc':(width,0),'maskvc':(mask,0),'gamma':(.2,None),'pref':(pref,0),'psiref':(psi,0),'nleft':(l,0),'nright':(r,0)}})
    env.get_ego_state_async()
    curr=m._tensor(env.recv_egostate())
    if k==int(os.getenv('START',0)):
     m._slack_weight=[float(os.getenv('SLACK',10)),10.]
     if 'GAIN' in os.environ:dyn._yaw_gain=float(os.environ['GAIN'])
     if 'SCALE' in os.environ:cost._ctx_net._base[:4]*=float(os.environ['SCALE'])
    z,st=m.forward(curr,par)
    plan=z.reshape(1,16,m._nv)
    env.ctrl2act_async(z[:,4:6].detach().clone())
    actions=env.recv_ctrl2act()
    env.step_async(actions)
    ids,_,_,term,trunc,info=env.recv_step()
    x=plan[:,:,:4]
    b=bar.forward(x,m.tcon(par['barrier'],'full'))
    valid=bool(st[0]==SQPStatus.CONVERGED.value)
    ang=x[:,:,2]-psi[:,:,0]
    cw=m._ones(16)
    cw[-1]=10.
    track=cw*((x[:,:,:2]-pref).square().sum(2)+torch.atan2(ang.sin(),ang.cos()).square()+(x[:,:,3]-v[:,:,0]).square())
    losses=torch.stack((track.mean(),(torch.relu(.5-b[:,1:,:3]).square()*mask.unsqueeze(1)).amax(),torch.relu(.2-b[:,1:,3:]).square().amax()))
    if valid:parts.append(losses)
    d=info[0]
    row=dict(k=k,x=curr[0].tolist(),act=actions[0].tolist(),z=plan[0].tolist(),valid=valid,status=SQPStatus(int(st[0])).name,loss=losses.tolist(),b=b[0].tolist(),g=m._gamma[0].tolist(),cost=par['cost'][0]['hid'][0].tolist(),pref=pref[0].tolist(),psi=psi[0,:,0].tolist(),vr=v[0,:,0].tolist(),p=p[0].tolist(),yaw=h[0,:,:,0].tolist(),ids=[str(i).split('|')[0] for i in env._vids[0]],completion=float(d['route_completion']),**{key:d[key] for key in ('actual','before','after','contacts','lane','yellow','white','sidewalk','onlane')},**{key:bool(d[key]) for key in ('arrive_dest','crash','out_of_road')})
    print(json.dumps(row),file=output)
    if k%30==0:print(tag,k,d['route_completion'])
    if (term|trunc).item():break
   mat=torch.stack(parts)
   def risk(a):return .3*a.mean()+.7*a.topk(max(1,len(a)//10)).values.mean()
   total=torch.stack((mat[:,0].mean(),.5*risk(mat[:,1]),.5*risk(mat[:,2])))
   print('end',k+1,len(parts),d['route_completion'],d['arrive_dest'],d['crash'],d['out_of_road'],d['contacts'])
   print('loss',total.tolist(),total.sum().item())
   if total.requires_grad:
    params=[v for v in m.parameters() if v.requires_grad]
    vec=lambda vv:torch.cat([v.flatten() for v in vv])
    gs=[vec(torch.autograd.grad(q,params,retain_graph=True)) for q in total]
    opt=torch.optim.Adam(params,lr=1e-4)
    opt.load_state_dict(ck['optimizer'])
    orig=vec(params).detach()
    total.sum().backward()
    opt.step()
    delta=vec(params).detach()-orig
    print('grad norms and dot',[(g.norm().item(),float(g@delta)) for g in gs])
    print('cosines',torch.stack([g/g.norm() for g in gs])@torch.stack([g/g.norm() for g in gs]).T)
    if epoch==199:
     actual=torch.load(folder/'latest.pt',map_location=dev,weights_only=True)
     print('update max abs error',max(float((actual['state_dict'][k]-v.detach()).abs().max()) for k,v in m.named_parameters()))
 finally:env.close()

if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
