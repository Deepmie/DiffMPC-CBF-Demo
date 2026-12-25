import numpy as np,csv,json
from pathlib import Path
def wrap(a):return np.arctan2(np.sin(a),np.cos(a))
def body(x,ang):
 c,s=np.cos(ang),np.sin(ang)
 return np.stack([x[...,0]*c+x[...,1]*s,-x[...,0]*s+x[...,1]*c],axis=-1)
def smooth(x):return np.sqrt(x*x+.001)
def margin(x,ref):
 # Ref columns x, y, psi, left, right
 en=body(x[...,:2]-ref[...,:2],ref[...,2])[...,1]
 e=x[...,2]-ref[...,2]
 edge=.15+2.2575*smooth(np.sin(e))+.926*smooth(np.cos(e))
 return np.stack([ref[...,3]-en-edge, ref[...,4]+en-edge],axis=-1)
def load(tag):
 rows=sorted([json.loads(l) for l in open('../mle10/'+tag+'.jsonl')],key=lambda r:(r['seed'],r['k']))
 arr=lambda k:np.array([r[k] for r in rows])
 seed,k,z=arr('seed'),arr('k'),arr('z')
 before,after=[np.concatenate([np.load(f'data/{tag}{s}.npz')[key] for s in range(201,211)]) for key in ['before','after']]
 ref=np.concatenate([arr('pref'),arr('psi')[...,None],arr('left'),arr('right')],-1)
 valid=arr('st')=='CONVERGED'
 np.testing.assert_allclose(margin(z,ref),arr('b')[:,:,3:],atol=1e-7)
 np.testing.assert_allclose(before[:,:4],arr('x'),atol=1.e-5,rtol=0)
 np.testing.assert_allclose(after[:,:4],arr('actual'),atol=1.e-5,rtol=0)
 return dict(x=before,y=after,z=z,r=ref,seed=seed,k=k,valid=valid,out=arr('out_of_road'),act=arr('act'),crash=arr('crash'),done=arr('term')|arr('trunc'))
def write(path,rows):
 with open(path+'.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def nominal(x,u):
    a,d=u[...,0],u[...,1]
    v=x[...,3]
    beta=np.arctan(1.4166/2.46894*np.tan(d))
    return np.stack([.1*v*np.cos(beta),.1*v*np.sin(beta),.1*.55*v*np.sin(beta)/1.4166,v+.1*a],axis=-1)
def local(x,y):
    return np.concatenate([body(y[...,:2]-x[...,:2],x[...,2]),wrap(y[...,2]-x[...,2])[...,None],y[...,3:4]],-1)
def global_xy(x,loc):
    return np.concatenate([x[...,:2]+body(loc[...,:2],-x[...,2]),(x[...,2]+loc[...,2])[...,None],loc[...,3:4]],-1)
def extended(x):
    return np.stack([x[...,3],body(x[...,4:6],x[...,2])[...,1],x[...,6],x[...,7]*np.deg2rad(40)],axis=-1)
def model_inputs(ext,u,mode):
    v,vy,w,prev=np.moveaxis(ext,-1,0)
    a,d=u[...,0],u[...,1]
    fs=[v,a,d,v*d,v*np.tan(d),a*d,abs(d),d*d,v*d*d,d*d*d,abs(a),d*abs(d),v*v*d,v*abs(d)]
    if mode!='nohist':
        fs += [prev,prev*v,prev*abs(prev),d-prev,np.abs(d-prev),v*(d-prev)**2,d*prev,v*abs(prev),prev**2,prev*a,d*abs(prev),prev*abs(d)]
    if mode=='full':
        fs += [vy,w,w*v,vy*v,vy*d,w*d,w*vy,w*abs(w),vy*abs(vy),w*abs(d),vy*abs(d),w**2,vy**2,w*a,vy*a,vy*prev,w*prev]
    return np.stack(fs,axis=-1)
class Ridge:
    def __init__(self,x,y,penalty=1.):
        self.mu=x.mean(0); self.std=x.std(0).clip(1.e-5); self.out=y.mean(0)
        xx=(x-self.mu)/self.std
        self.w=np.linalg.solve(xx.T@xx+penalty*np.eye(xx.shape[1]),xx.T@(y-self.out))
    def __call__(self,x):return (x-self.mu)/self.std@self.w+self.out
def metrics(ph,actual):
    delta=ph-actual
    danger=actual<.2;alarm=ph<.2
    return dict(n=len(ph),mae=abs(delta).mean(),bias=delta.mean(),p95optimistic=np.quantile(delta,.95),danger=int(danger.sum()),miss=int((danger&~alarm).sum()),false_alarm=int((~danger&alarm).sum()))
