import torch,numpy as np,os,sys
from pathlib import Path
from mle.system import MetaDriveBarrier,MetaDriveDynamic,MetaDriveCost,SystemParams
from diffmpc_cbf_cp import DmcfAdap
from diffmpc_cbf_cp.base import SQPStatus
def build(B,dev):
    device=torch.device(dev)
    dt=(device,torch.float64)
    torch.manual_seed(42)
    cost=MetaDriveCost(4,2,5,15,10.,*dt)
    dyn=MetaDriveDynamic(4,2,15,2.46894,1.4166,.1,.55,.001,*dt)
    bar=MetaDriveBarrier(4,2,5,15,2,4.515,1.852,.001,.1,.15,*dt)
    return DmcfAdap(4,2,5,15,2,B,cost,dyn,bar,torch.tensor([-5.,-np.deg2rad(40)],device=device),torch.tensor([2.8,np.deg2rad(40)],device=device),slack_weight=[1e3,1e3],two_order_mode='heading',device=device,dtype=torch.float64)
def read(f):return torch.load(f,weights_only=True,map_location='cpu')['state_dict']
init=read('data/initial.pt')
end=read('data/ckpt/best_training.pt')
def weights(tag):
    if tag=='initial':return init
    if tag=='best':return end
    if tag=='latest' or tag.isdigit():return read('data/ckpt/'+('latest' if tag=='latest' else 'epoch_'+tag)+'.pt')
    prefix={'vh':'_barrier.vhgm_net','rd':'_barrier.rdgm_net','cost':'_cost'}[tag]
    return {k:end[k] if k.startswith(prefix) else v for k,v in init.items()}
d=dict(np.load('inputs.npz'))
def batch(ids,dev):
    t={name:torch.as_tensor(d[name][ids],device=dev,dtype=torch.float64) for name in ['x','previous','pref','psiref','nleft','nright','vref','pvc','psivc','lenvc','widvc','maskvc','z','b']}
    pm=SystemParams({'cost':{k:(t[k],0) for k in ['pref','psiref','vref']},'barrier':{k:(t[k],0) for k in ['pref','psiref','nleft','nright','pvc','psivc','lenvc','widvc','maskvc']}})
    return t,pm
def select():
    rng=np.random.default_rng(42)
    picks=[]
    for i in range(203,211):
        idx=np.flatnonzero((d['seed']==i)&(d['k']>=40)&(d['st']=='CONVERGED'))
        for j in [slice(0,3),slice(3,5)]:
            choices=idx[np.argsort(d['b'][idx,1:,j].min((1,2)))]
            picks.extend([v for v in choices if v not in picks][:4])
        picks.extend(rng.choice([v for v in idx if v not in picks],size=4,replace=False))
    return np.array(picks)
def measure(z,b,t):
    diff=z[:,:,:2]-t['pref']
    yaw=z[:,:,2]-t['psiref'][:,:,0]
    ww=z.new_ones((16,));ww[-1]=10
    track=((diff.square().sum(-1)+torch.atan2(yaw.sin(),yaw.cos()).square()+(z[:,:,3]-t['vref'][:,:,0]).square())*ww).mean(1)
    hr=b[:,1:,3:].amin((1,2)); hv=b[:,1:,:3].amin((1,2))
    return torch.stack([track,hr,hv,torch.relu(.2-hr).square(),torch.relu(.5-hv).square(),z[:,0,4],z[:,0,5],z[:,1,3],z[:,-1,3]],dim=1)
@torch.no_grad()
def solve(tag):
    ids=select()
    dev='cuda:0'
    net=build(len(ids),dev)
    assert all(torch.equal(v.cpu(),init[k]) for k,v in net.state_dict().items())
    net.load_state_dict(weights(tag))
    t,pm=batch(ids,dev)
    b_ref=net._barrier(t['z'][...,:4],net.tcon(pm['barrier'],'full'))
    torch.testing.assert_close(b_ref,t['b'],atol=1e-6,rtol=1e-6)
    net._zeta_cache.copy_(t['previous'])
    z,status=net(t['x'],pm)
    z=torch.nn.functional.pad(z,(0,16*16-net._vardim)).view(-1,16,16)
    b=net._barrier(z[...,:4],net.tcon(pm['barrier'],'full'))
    ms=measure(z,b,t)
    ok=(status==SQPStatus.CONVERGED.value)
    print(tag,len(ids),'ok',int(ok.sum()),'means',ms[ok].mean(0))
    np.savez('probe_'+tag+'.npz',ids=ids,valid=ok.cpu().numpy(),m=ms.cpu().numpy(),status=status.cpu().numpy())
if __name__=='__main__':
    for tag in sys.argv[1:]:solve(tag)
