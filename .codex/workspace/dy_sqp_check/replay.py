from audit import *
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for p in sorted((root/'log/ct-br-mle/tsb').glob('train*')):
    e=EventAccumulator(str(p)).Reload()
    print(p.name,[round(x.value,5) for x in e.Scalars(e.Tags()['scalars'][0])])
latest=torch.load(root/'log/ct-br-mle/ckpt/latest.pt',map_location='cpu',weights_only=True)
print('epochs',ckpt['epoch'],latest['epoch'])
for k,v in ckpt['state_dict'].items():print(k,torch.equal(v,latest['state_dict']['_dynamic.'+k]))
for k,v in latest['state_dict'].items():
    if '_cost.' in k and 'net.2.' in k: print(k,v.abs().amax(-1) if v.ndim==2 else v)
print('15-step in-sample replay (n, mean end position error, P95, mean abs angle degrees, mean abs speed error)')
ix=windows(15,data)
for mode in ['broadcast','recursive']:
    x=tau[ix[:,0],:7]
    for j in range(15):
        z=torch.cat([x,tau[ix[:,j],7:]],1)
        if j==0 or mode=='recursive': hid=model._get_hidden(z,None)
        x=model(z[:,None],({'hid':hid},{'hid':0}))[:,0]
    err=x-y[ix[:,-1]]
    for subset in ['all','bounded']:
        keep=np.ones(len(ix),dtype=bool) if subset=='all' else ((tau[ix,7]>=-5.00001)&(tau[ix,7]<=2.80001)&(tau[ix,8].abs()<=np.deg2rad(40.)+1e-5)).all(1)
        er=err[keep]
        dp=er[:,:2].norm(dim=1)
        print(mode,subset,len(dp),*[round(v.item(),5) for v in (dp.mean(),dp.quantile(.95),er[:,2].sin().atan2(er[:,2].cos()).rad2deg().abs().mean(),er[:,3].abs().mean())])
