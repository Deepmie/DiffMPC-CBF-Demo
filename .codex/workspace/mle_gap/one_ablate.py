from models import *
def run():
    a,pool=cv_traces()
    x,y,z,r,seed,V=[a[k] for k in ['x','y','z','r','seed','valid']]
    y=y[:,:4];u=z[:,0,4:6]
    h=margin(y,r[:,1]).min(1)
    orig=z[:,1,:4]
    # One-step ablations with the same seed held out at both speeds.
    obs=extended(x)
    pp={'mpc':orig}
    for mode in ['nohist','prev','full','full10','gain','velocity']:
        out=np.zeros_like(y)
        for s in range(201,211):
            keep=a if mode=='full10' else pool
            tr=(keep['seed']!=s)&keep['valid']&~keep['crash']
            te=seed==s
            if mode in ['gain','velocity']:
                tx=keep['x'][tr]; ty=keep['y'][tr]; tu=keep['z'][tr,0,4:6];dy=local(tx,ty);nom=nominal(tx,tu)
                coef=np.sum(nom[:,1:3]*dy[:,1:3],0)/np.sum(nom[:,1:3]**2,0)
                l=nominal(x[te],u[te])
                if mode=='gain':l[:,1:3]*=coef
                else:
                    l[:,:2]=.1*body(x[te,4:6],x[te,2])
                    l[:,2]=.1*x[te,6]
                out[te]=global_xy(x[te],l)
            else:
                key='full' if mode=='full10' else mode
                model=fit(keep,tr,key)
                out[te]=rollout(model,key,x[te],u[te,None,:])[:,0]
        pp[mode]=out
    risk=[]
    for nm,p in pp.items():
        pred=margin(p,r[:,1]).min(1)
        e=local(x,p)-local(x,y)
        errs=abs(e[V]).mean(0)*[1,1,180/np.pi,1]
        risk.append(dict(method=nm,**metrics(pred[V],h[V]),critical=abs(pred-h)[V&(h<.2)].mean(),large_angle=abs(pred-h)[V&(abs(u[:,1])>np.deg2rad(20))].mean(),dx=errs[0],dy=errs[1],yaw_deg=errs[2],speed=errs[3]))
    print(*risk[0])
    for row in risk:print(*(round(v,5) if isinstance(v,float) else v for v in row.values()))
    write('one_ablation',risk)
    print('206 step,actual,nominal,corrected')
    for i in np.where(V&(seed==206)&(a['k']>=64))[0]:
        print(a['k'][i],h[i].round(3),*(round(margin(pp[k][i],r[i,1]).min(),3) for k in ['mpc','prev','full']))
    print('actual vs predicted beta median ratio for delta>20')
    large=V&(abs(u[:,1])>np.deg2rad(20))
    print(np.median(local(x,y)[large,1:3]/local(x,orig)[large,1:3],axis=0))
    print('large turn displacement significant direction reversal')
    print(sum(large & (local(x,y)[:,1]*local(x,orig)[:,1]<0)),large.sum())
    np.savez_compressed('one.npz',**pp)
if __name__=='__main__':run()
