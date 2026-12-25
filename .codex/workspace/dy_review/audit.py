import numpy as np
from pathlib import Path
log=Path('../../../log/dy-ctbr-mle')
data=np.loadtxt(log/'dynamic.csv',delimiter=',',skiprows=1)
z=data[:,1:-7].reshape(-1,15,9)
s=data[:,-7:]
if __name__=='__main__':
 print(len(data),'finite',np.isfinite(data).all())
 for name,d in zip('px py yaw v vy r prev acc steer'.split(),z[:,0].T): print(name,np.quantile(d,[0,.01,.5,.99,1]))
 print('plan steering max',np.abs(z[:,:,8]).max(),'vy change',np.abs(z[:,:,4]-z[:,0:1,4]).max(),'dprev actual err',abs(z[:,0,8]-s[:,-1]).max())
 print('env n steps max-x max-y-diff max-steer-deg last-v min-action n gaps')
 for j in range(10):
    m=data[:,0]==j
    y=s[m]
    seq=z[m,0]
    print(j,len(seq),y[:,0].max(),abs(y[:,1]-7).max(),np.rad2deg(abs(seq[:,8])).max(),y[-1,3],seq[:,7].min(),(abs(y[:-1]-seq[1:,:7]).max(1)>1e-4).sum())
 print('ctrl<1deg',np.sum(abs(z[:,0,8])<np.deg2rad(1)), 'negative accel',np.sum(z[:,0,7]<0))
 print('end 0',np.round(z[data[:,0]==0,0,:][-6:],6))
 from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
 for p in log.rglob('train_loss_loss'):
    tb=EventAccumulator(str(p)).Reload()
    for t in tb.Tags()['scalars']:
        a=tb.Scalars(t)
        print(p,len(a),t,a[0].value,a[-1].value,min(v.value for v in a))
 import torch
 ck=torch.load(log/'ckpt/pretrain_latest.pt',map_location='cpu',weights_only=True)
 print(ck['epoch'],list(ck['state_dict']))
