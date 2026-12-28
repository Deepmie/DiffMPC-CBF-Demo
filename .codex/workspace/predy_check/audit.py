from pathlib import Path
import numpy as np
import pandas as pd
import torch
from exp.system import MetaDriveDynamic, MetaDriveDynamicBicycleModel

root=Path(__file__).resolve().parents[3]
csv=root/'examples/metadrive-parallel/experiments/dy-ctbr-mle/predy/data/dynamic.csv'
checkpoint=root/'log/dy-ctbr-mle/predym/ckpt/pretrain_latest.pt'
data=pd.read_csv(csv)
tau=torch.tensor(data.iloc[:,2:11].to_numpy(),dtype=torch.float64)
y=torch.tensor(data.iloc[:,11:].to_numpy(),dtype=torch.float64)
args=(7,2,15,2.46894,1.4166,0.1,0.55,1e-3,torch.device('cpu'),torch.float64)
model=MetaDriveDynamic(*args)
bike=MetaDriveDynamicBicycleModel(*args)
ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
model.load_state_dict({k.removeprefix('_dynamic.'):v for k,v in ckpt['state_dict'].items() if k.startswith('_dynamic.')})
model.eval().requires_grad_(False)
def predict(z,mode):
    dyn=bike if mode=='bike' else model
    hid=({'hid': dyn._get_hidden(z,None)},{'hid':0}) if mode=='res' else ({'hid':0.0},{'hid':None})
    return dyn(z[:,None],hid)[:,0]
def windows(h,frame):
    indices=[]
    for _,d in frame.groupby(['label','env_id']):
        ix=d.index.to_numpy(copy=True)
        gaps=(tau[ix[1:],:7]-y[ix[:-1]]).abs().amax(1)>1e-4
        for segment in np.split(ix,np.where(gaps.numpy())[0]+1):
            if len(segment)>=h:
                indices.append(np.lib.stride_tricks.sliding_window_view(segment,h))
    return np.concatenate(indices)
def report(frame,methods):
    for h in (1,3,5,10,15):
        ix=windows(h,frame)
        for name,pred in methods.items():
            x=tau[ix[:,0],:7]
            for j in range(h):
                z=torch.cat([x,tau[ix[:,j],7:]],1)
                x=pred(z)
            err=x-y[ix[:,-1]]
            dp=err[:,:2].norm(dim=1)
            ang=err[:,2].sin().atan2(err[:,2].cos()).rad2deg().abs()
            stats=[dp.mean(),dp.quantile(.95),ang.mean(),*err[:,3:6].abs().mean(0)]
            print(h,len(ix),name,*[round(s.item(),6) for s in stats])
if __name__=='__main__':
    torch.set_num_threads(2)
    print('h, windows, method, mean L2 position (m), p95 position, abs yaw (deg), abs speed, abs vy, abs yaw rate')
    report(data,{m:lambda z,m=m:predict(z,m) for m in ('base','bike','res')})
    z=torch.tensor([[5.,7.,0.,8.,0.,0.,0.,0.1,0.1]],dtype=torch.float64)
    for hid,dims in [(0.0,None),(model._get_hidden(z,None),0)]:
        jac=model(z[:,None],({'hid':hid},{'hid':dims}),order=1)
        print('SQP dnext/ddelta',jac[0,0,:,8])
    step=torch.zeros_like(z)
    step[0,8]=1e-6
    print('full finite difference',(predict(z+step,'res')-predict(z-step,'res'))/2e-6)
    err=predict(tau,'res')-y
    err[:,2]=err[:,2].sin().atan2(err[:,2].cos())
    loss=(err[:,:6]/err.new_tensor([1.,1.,.2,1.,.5,.5])).square().mean(1)
    print('loss',loss.mean().item())
    end=data.groupby(['label','env_id']).tail(1).index.to_numpy(copy=True)
    print('terminal fraction',loss[end].sum()/loss.sum())
    print(data.iloc[loss.topk(8).indices.numpy()].round(3).to_string())
