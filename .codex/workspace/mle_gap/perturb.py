"""Paired steering perturbations around the original first input, no replanning."""
from replay import act, state, MetaDriveEnv, get_config
from rich import *

def paired():
    a=load('base')
    env=MetaDriveEnv(get_config(10,201,False))
    rows=[]
    try:
        for s in range(201,211):
          ix=np.flatnonzero(a['seed']==s)
          params=list(np.load(f'data/fold{s}.npz').values())
          angles=abs(np.rad2deg(a['z'][ix,0,5]))
          rng=np.random.default_rng(100+s)
          valid=a['valid'][ix]&(a['x'][ix,3]>7)
          sel=[]
          for lo,hi in [(0,5),(5,20),(20,37.99)]:
              ids=np.flatnonzero(valid&(angles>=lo)&(angles<hi))
              sel.extend(rng.choice(ids,size=min(5,len(ids)),replace=False))
          for k in sorted(set(sel+([61,63,65,66,67,68,69,70] if s==206 else []))):
            i=ix[k]
            assert a['k'][i]==k and a['valid'][i]
            X=np.repeat(a['x'][i:i+1],2,axis=0)
            U=np.repeat(a['z'][i:i+1,:5,4:6],2,axis=0)
            U[:,0,1]+=np.deg2rad([-2.,2.])
            assert abs(U[:,0,1]).max()<np.deg2rad(40)
            Ys=[]
            for commands in U:
                env.reset(seed=s)
                for j in ix[:k]:env.step(a['act'][j].astype(np.float32))
                v=env.agent
                if abs(state(v)-X[0]).max()>1.e-4:
                    env.close()
                    env=MetaDriveEnv(get_config(10,201,False))
                    env.reset(seed=s)
                    for j in ix[:k]:env.step(a['act'][j].astype(np.float32))
                    v=env.agent
                np.testing.assert_allclose(state(v),X[0],atol=1.e-4,rtol=0)
                seq=[]
                for u in commands:
                    _,_,tm,tc,_=env.step(act(v,u))
                    seq.append(state(v)[:4])
                    if tm or tc:break
                Ys.append(seq)
            n=min(map(len,Ys))
            obs=np.asarray([y[:n] for y in Ys])
            for model,Y in [('actual',obs),('nominal',rollout(None,'raw',X,U)),('mlp',nnroll(params,X,U))]:
                h=margin(Y[:,:n],a['r'][i,1:n+1]).min(-1)
                y=body(Y[:,:n,:2]-X[:1,:2],X[0,2])[...,1]
                for j in range(n):
                    rows.append(dict(seed=s,k=k,sample=k in sel,delta_deg=np.rad2deg(U[:,0,1].mean()),model=model,step=j+1,
                        diff_y_cm=100*(y[1,j]-y[0,j]),diff_h_cm=100*(h[1,j]-h[0,j])))
    finally:env.close()
    write('perturb',rows)
if __name__=='__main__':paired()
