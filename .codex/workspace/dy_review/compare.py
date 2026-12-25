from pathlib import Path
from dy.predy.offline import *
import sys
folder=Path(sys.argv[1] if len(sys.argv)>1 else 'sample')
out=Path(sys.argv[2] if len(sys.argv)>2 else 'fit')
d=episodes(folder,'cpu')
m=make_dynamic('cpu')
old=torch.load('../../../log/dy-ctbr-mle/ckpt/pretrain_latest.pt',map_location='cpu',weights_only=True)
new=torch.load(out/'dynamic_best.pt',map_location='cpu',weights_only=True)
results={}
for key,weights in [('inertia',{}),('old',{k.removeprefix('_dynamic.'):v for k,v in old['state_dict'].items() if k.startswith('_dynamic.')}),('new',new['dynamic'])]:
 if weights:m.load_state_dict(weights)
 metrics=evaluate(m,d['test'])
 print(key,metrics)
 results[key]=metrics
(out/'compare.json').write_text(json.dumps(results,indent=2))
x,u=max(d['test'],key=lambda pair:pair[1][:,1].abs().sum())
idx=u[:,1].abs().topk(15).indices
tau=torch.cat([x[idx],u[idx]],1)[None]
params=({'hid':0.},{'hid':None})
pred=m(tau,params)
jac=m(tau,params,order=1)
assert jac.isfinite().all()
du=torch.zeros_like(tau)
du[:,:,-1]=1.e-6
sel=tau[0,:,-1].abs()>1.e-5
assert sel.all()
torch.testing.assert_close(jac[0,sel,:,-1], ((m(tau+du,params)-m(tau-du,params))/(2.e-6))[0,sel],rtol=1.e-5,atol=1.e-6)
print('jac',jac.shape,sel.sum(),jac[0,sel,:6,8].abs().max())
