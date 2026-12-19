"""Paired off-policy diagnostic; fit on the same fixed training snapshots only."""
from metadrive_parallel.experiments.ct_br.panel import *
d=np.load('risk.npz')
dev=torch.device('cpu');dt=torch.float64
limit=torch.tensor([5.,pi/4],dtype=dt)
v={k:torch.tensor(d[k],dtype=dt) for k in d.files}
for margin in [0.,.5]:
 cost=MetaDriveCost(4,2,5,15,10.,dev,dt)
 dyn=MetaDriveDynamic(4,2,15,4.51,.1,.001,dev,dt)
 bar=MetaDriveBarrier(4,2,5,15,2,4.51,1.852,.001,dev,dt)
 m=ParallelDiffMPCBF(4,2,5,15,2,len(d['x']),cost,dyn,bar,-limit,limit,dtype=dt,two_order_mode='heading')
 m.load_state_dict(torch.load('log/ct-br/ckpt/ckpt.pt',map_location='cpu',weights_only=True)['state_dict'])
 dyn.requires_grad_(False)
 opt=torch.optim.Adam([*cost.parameters(),*bar.parameters()],lr=.0005)
 w=torch.ones(16,dtype=dt);w[-1]=10.
 for i in range(6):
  opt.zero_grad()
  m.reset()
  params=SystemParams(dict(cost={'pref':(v['pref'],0),'psiref':(v['psiref'],0),'vref':(10.,None)},barrier={k:(v[k],0) for k in 'pref psiref nleft nright pvc psivc lenvc widvc maskvc'.split()}))
  z,st=m(v['x'],params)
  z=z.view(len(st),16,11)
  h=bar(z[...,:4],m.tcon(params['barrier'],'full'))
  es,en,ep=get_lateral_error(z[...,:4],v['pref'],v['psiref'])
  valid=st==1
  obj=(w*(es**2+en**2+ep**2+(z[...,3:4]-10)**2).squeeze(-1))[valid].sum()
  road=torch.relu(-h[valid,:,3:]).square().sum()
  hv=h[valid,:,:3]
  loss=obj+road+(torch.relu(-hv).square().sum() if not margin else 3*torch.relu(margin-hv).square().sum())
  print(margin,i,valid.tolist(),round(obj.item(),4),round(torch.relu(.5-hv).square().sum().item(),4),round(hv.min().item(),4),int((hv.amin((1,2))<0).sum()))
  if i<5:
   loss.backward()
   assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in bar.parameters())
   opt.step()
 torch.save({'state_dict':m.state_dict()},f'fit{margin}.pt')
