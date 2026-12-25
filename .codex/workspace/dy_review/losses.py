from audit import *
import torch
from dy.system import MetaDriveDynamic
m=MetaDriveDynamic(7,2,15,2.46894,1.4166,.1,.55,1e-3,torch.device('cpu'),torch.float64)
ck=torch.load(log/'ckpt/pretrain_latest.pt',map_location='cpu',weights_only=True)
def analyze(model):
 with torch.no_grad():
    x=torch.from_numpy(z)
    y=model.forward(x,({'hid':model._get_hidden(x[:,0],None)},{'hid':0}))[:,0,:].numpy()
 e=((y[:,:6]-s[:,:6])/[1,1,.2,1,.5,.5])**2
 print('mse',e.mean(),'frac', e.sum(0)/e.sum(),'mae',abs(y-s).mean(0))
 idx=e.sum(1).argsort()[::-1]
 print('top1,top2', e[idx[0]].sum()/e.sum(), e[idx[:2]].sum()/e.sum(), 'terminal',[(int(data[k,0]),k==np.where(data[:,0]==data[k,0])[0][-1]) for k in idx[:2]])
 print('top10',e[idx[:10]].sum()/e.sum(),'v<.5',e[z[:,0,3]<.5].sum()/e.sum(),'p95',np.percentile(abs(y-s),95,axis=0))
 for k in idx[:8]:print(k,data[k,0],z[k,0,[0,3,7]].round(3),y[k,3].round(4),s[k,3:].round(4))
analyze(m)
m.load_state_dict({k[9:]:v for k,v in ck['state_dict'].items() if k.startswith('_dynamic.')})
analyze(m)
