from pathlib import Path
import sys,json,random
import numpy as np
import torch
from math import pi
from drive.system import MetaDriveCost, MetaDriveBarrier, MetaDriveDynamic
from diffmpc_cbf_cp import DmcfAdo,DmcfAdap,SystemParams,SQPStatus

def replay(group,files,split=False):
 random.seed(42)
 np.random.seed(42)
 torch.manual_seed(42)
 dev=torch.device('cuda',0)
 dt=torch.float64
 many=group=='mle'
 n=10 if many else 1
 if many:from drive.mle_env import ParallelEnv,get_config
 else:from drive.env import ParallelEnv,get_config
 env=ParallelEnv(n,get_config(n,203,False),2,15,.1,10.,3,**({'seeds':list(range(203,213))} if many else {}))
 try:
  cost=MetaDriveCost(4,2,5,15,10.,dev,dt)
  dyn=MetaDriveDynamic(4,2,15,4.51,.1,.001,dev,dt)
  bar=MetaDriveBarrier(4,2,5,15,2,4.51,1.852,.001,dev,dt)
  bound=torch.tensor([5.,pi/4],device=dev,dtype=dt)
  m=(DmcfAdap if many else DmcfAdo)(4,2,5,15,2,n,cost,dyn,bar,-bound,bound,two_order_mode='heading',device=dev,dtype=dt)
  dyn.requires_grad_(False)
  m.train()
  folder=Path('../../../log/ct-br-'+group+'/ckpt')
  for name in files:
   ck=torch.load(folder/(name+'.pt'),map_location='cpu',weights_only=True)
   m.load_state_dict(ck['state_dict'])
   print('recorded',ck['metrics'],ck['eval_loss'],flush=True)
   tag=('split' if split else group)+str(ck['epoch'])
   m.reset()
   if many:env.reset_async()
   else:env.reset_async([203])
   env.recv_step(n)
   left=None
   parts=[]
   with open(tag+'.jsonl','w') as output,torch.set_grad_enabled(not many and 'safe' in name):
    for k in range(500):
     env.get_transitor_data_async(left)
     pref,psi,l,r,p,h,length,width,mask=map(m._tensor,env.recv_transitor())
     par=SystemParams({'cost':{'pref':(pref,0),'psiref':(psi,0),'vref':(10.,None)},
         'barrier':{'pvc':(p,0),'psivc':(h,0),'lenvc':(length,0),'widvc':(width,0),'maskvc':(mask,0),'gamma':(.2,None),'pref':(pref,0),'psiref':(psi,0),'nleft':(l,0),'nright':(r,0)}})
     env.get_ego_state_async(left)
     curr=m._tensor(env.recv_egostate())
     z,st=m.forward(curr,par,**({'env_ids':left} if many else {}))
     plan=z.reshape(len(z),16,m._nv)
     env.ctrl2act_async(z[:,4:6].detach().clone(),left)
     actions=env.recv_ctrl2act()
     env.step_async(actions,left)
     ids,_,_,term,trunc,info=env.recv_step()
     x=plan[:,:,:4]
     b=bar.forward(x,m.tcon(par['barrier'],'full'))
     valid=st==SQPStatus.CONVERGED.value
     ang=x[:,:,2]-psi[:,:,0]
     cw=m._ones(16)
     cw[-1]=10.
     track=cw*((x[:,:,:2]-pref).square().sum(2)+torch.atan2(ang.sin(),ang.cos()).square()+(x[:,:,3]-10).square())
     losses=torch.stack((track.mean(1),.5*torch.relu(.5-b[:,:,:3]).square().sum(2).mean(1),.5*torch.relu(-b[:,:,3:]).square().sum(2).mean(1)),1)
     parts.append(losses[valid])
     for j,i in enumerate(ids):
      d=info[j]
      row=dict(k=k,seed=int(i)+203,x=curr[j].tolist(),u=z[j,4:6].tolist(),next=x[j,1].tolist(),valid=bool(valid[j]),loss=losses[j].tolist(),hmin=[float(bb.detach().min()) for bb in (b[j,:,:3],b[j,:,3:])],h1=b[j,1].tolist(),smax=[float(ss.detach().max()) for ss in (plan[j,:14,6:9],plan[j,:14,9:11],plan[j,0,11:14],plan[j,0,14:16])],completion=float(d['route_completion']),**{key:d[key] for key in ('actual','yellow','white','sidewalk','onlane')},**{key:bool(d[key]) for key in ('arrive_dest','crash','out_of_road')})
      print(json.dumps(row),file=output)
     left=ids[~(term|trunc).flatten()]
     if k%40==0:print(tag,k,left,flush=True)
     if len(left)==0:break
    total=torch.cat(parts).mean(0)
    print('loss components',total.tolist(),total.sum().item(),flush=True)
    if total.requires_grad:
     params=[v for v in m.parameters() if v.requires_grad]
     actual=torch.load(folder/f"epoch_{ck['epoch']+1}.pt",map_location=dev,weights_only=True)
     vec=lambda vv:torch.cat([v.flatten() for v in vv])
     delta=vec([actual['state_dict'][k]-v.detach() for k,v in m.named_parameters() if v.requires_grad])
     print('delta norm',delta.norm().item(),'max',delta.abs().max().item(),flush=True)
     if split:
      assert all(len(a)==1 for a in parts)
      loss=torch.cat(parts)
      for label,start,end in [('start',0,30),('middle',30,len(parts)-15),('last',len(parts)-15,len(parts))]:
       for j in range(3):
        term=loss[start:end,j].sum()/len(parts)
        g=vec(torch.autograd.grad(term,params,retain_graph=True))
        print(label,j,'value',term.item(),'grad',g.norm().item(),'dot',float(g@delta),flush=True)
      continue
     gs=[vec(torch.autograd.grad(q,params,retain_graph=True)) for q in total]
     for g in gs:print('grad',g.norm().item(),'dot',float(g@delta),flush=True)
     print('cosine track/safety',float(torch.cosine_similarity(gs[0],gs[1]+gs[2],dim=0)),flush=True)
     opt=torch.optim.Adam(params,lr=5e-4)
     opt.load_state_dict(ck['optimizer'])
     total.sum().backward()
     opt.step()
     print('update max abs error',max(float((actual['state_dict'][k]-v.detach()).abs().max()) for k,v in m.named_parameters()),flush=True)
 finally:env.close()

if __name__=='__main__':replay(sys.argv[1],sys.argv[2:])
