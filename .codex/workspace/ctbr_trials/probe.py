"""Fixed-state gradient audit on scenario 203. Never update model weights here."""
from metadrive_parallel.experiments.ct_br.panel import *
from metadrive_parallel.env.transitor import EnvTransitor
from metadrive.envs import MetaDriveEnv
import json
data=[json.loads(l) for l in open('../ctbr_review/trace.jsonl')]
steps=list(range(114,129))
if not os.path.exists('road.npz'):
 env=MetaDriveEnv(get_config(10,201,False));road=[]
 try:
  env.reset(seed=203)
  t=EnvTransitor(env,15,.1,10,3);t.init_object()
  for i,r in enumerate(data):
   if i+1 in steps:
    pf,ps,le,ri=t._path_planning(np.zeros((16,2)),np.zeros((16,1)),np.zeros((16,1)),np.zeros((16,1)))
    assert np.allclose(pf,r['ref'],atol=1e-5)
    road.append([le,ri])
   env.step(r['act'])
 finally:env.close()
 np.savez('road.npz',road=road)
dev=torch.device('cpu');dt=torch.float64
cost=MetaDriveCost(4,2,5,15,10.,dev,dt)
dyn=MetaDriveDynamic(4,2,15,4.51,.1,.001,dev,dt)
bar=MetaDriveBarrier(4,2,5,15,2,4.51,1.852,.001,dev,dt)
lim=torch.tensor([5.,pi/4],dtype=dt)
m=ParallelDiffMPCBF(4,2,5,15,2,len(steps),cost,dyn,bar,-lim,lim,dtype=dt,two_order_mode='heading')
m.load_state_dict(torch.load('log/ct-br/ckpt/ckpt.pt',map_location='cpu',weights_only=True)['state_dict'])
def val(k,offset=0):return torch.tensor([data[i-1+offset][k] for i in steps],dtype=dt)
prev=val('plan',-1)
m._zeta[:,:15,4]=prev[:,:,3].diff(dim=1)/.1
m._zeta[:,:15,5]=torch.atan(2*torch.tan(torch.asin(prev[:,:,2].diff(dim=1)*2.255/(.1*prev[:,:15,3]))))
common={'pref':(val('ref'),0),'psiref':(val('yaw'),0)}
le,ri=torch.tensor(np.load('road.npz')['road'],dtype=dt).unbind(1)
params=SystemParams({'cost':{**common,'vref':(10.,None)},'barrier':{**common,'pvc':(val('ob'),0),'psivc':(val('oyaw'),0),'lenvc':(val('length'),0),'widvc':(val('width'),0),'maskvc':(val('mask'),0),'nleft':(le,0),'nright':(ri,0)}})
z,st=m(val('state'),params)
z=z.view(len(steps),16,11)
h=bar(z[...,:4],m.tcon(params['barrier'],'full'))[...,:3]
print('statuses',st.tolist(),'hmin',h.amin((1,2)).detach().numpy(),'max control difference', (z[:,0,4:6]-val('u')).abs().max().item())
es,en,ep=get_lateral_error(z[...,:4],val('ref'),val('yaw'))
w=torch.ones(16,dtype=dt);w[-1]=10
obj=(w*(es**2+en**2+ep**2+(z[...,3:4]-10)**2).squeeze(-1)).sum()
def gradient(loss):
 return torch.cat([v.flatten() for v in torch.autograd.grad(loss,tuple(bar.vhgm_net.parameters()),retain_graph=True)])
g=gradient(obj)
print('tracking',g.norm().item())
for margin in [0,.25,.5,1.]:
 loss=(torch.relu(margin-h)**2).sum()
 v=gradient(loss)
 print('margin',margin,'plans',int((h.amin((1,2))<margin).sum()),'loss',loss.item(),'grad',v.norm().item(),'cosine',torch.nn.functional.cosine_similarity(v,g,dim=0).item())
