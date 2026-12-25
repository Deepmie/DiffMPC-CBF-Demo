from rich import *
from gap_regression import feat
def report():
    a=load('base');p={**np.load('preds.npz'),**np.load('rich.npz')}
    ss=np.load('direct.npz')
    seeds=a['seed'];x=a['x'];v=a['valid']
    R=a['r'][:,1:]
    cmp=[]
    def score(group,truth,which,forecasts):
        for name,pred in forecasts.items():cmp.append(dict(group=group,model=name,**metrics(pred[which],truth[which])))
    actual=p['actual'];close=p['real']
    valid_a=np.isfinite(actual[:,:,0]);valid_c=np.isfinite(close[:,:,0])
    n=valid_a.sum(1)
    # Reports for events before the horizon. Compare all forecasts over 15
    # nodes with the outcome to termination, separately from full prefixes.
    actualmin=np.where(valid_a,margin(actual,R).min(2),np.inf).min(1)
    full=v&(n==15)
    mdl={k:margin(p[k],R).min((1,2)) for k in ['mpc','full','branchridge','mlp']}
    mdl['gap']=ss['gap']
    score('to_end',actualmin,v,mdl)
    score('early',actualmin,v&~full,mdl)
    score('exit',actualmin,v&p['flags'][:,0],mdl)
    score('complete',actualmin,full,{k:f for k,f in mdl.items() if k!='gap'})
    score('observed_prefix',actualmin,v,{k:np.where(valid_a,margin(p[k],R).min(2),np.inf).min(1) for k in ['mpc','mlp']})
    actualc=margin(close,R).min((1,2))
    # Known future controls only as a diagnostic after the fact.
    cc=np.zeros_like(a['z'][:,:15,4:6])
    for j in range(15):cc[:,j]=np.roll(a['z'][:,0,4:6],-j,axis=0)
    retros=np.zeros_like(close)
    for s in range(201,211):
        take=seeds==s
        params=list(np.load(f'data/fold{s}.npz').values())
        retros[take]=nnroll(params,x[take],cc[take])
    common=v&valid_a.all(1)&valid_c.all(1)
    retro=margin(retros,R).min((1,2))
    score('same_starts_open',actualmin,common,{'mpc':mdl['mpc'],'mlp':mdl['mlp']})
    score('same_starts_replan',actualc,common,{'mpc':mdl['mpc'],'mlp':mdl['mlp'],'mlp_posthoc_controls':retro})
    fresh=np.stack([np.roll(margin(a['y'],a['r'][:,1]).min(1),-j) for j in range(15)],1).min(1)
    print('closed geometry refresh MAE',np.abs(fresh-actualc)[common].mean())
    byseed=[]
    for s in range(201,211):
        for method,pred in mdl.items():byseed.append(dict(seed=s,model=method,**metrics(pred[v&(seeds==s)],actualmin[v&(seeds==s)])))
    write('byseed',byseed)
    for h in [1,3,5,10,15]:
        # Variable prefix evaluated only up to last observed action in each window.
        good=valid_a[:,:h]
        for m in ['mpc','mlp']:
            score('prefix_'+str(h),np.where(good,margin(actual[:,:h],R[:,:h]).min(2),np.inf).min(1),v,
                {m:np.where(good,margin(p[m][:,:h],R[:,:h]).min(2),np.inf).min(1)})
    files=[np.load('data/stress%d.npz'%i) for i in range(211,221)]
    X,U,Y,G,O=[np.concatenate([f[k] for f in files]) for k in ['x','u','y','r','out']]
    print('stress',len(X),'exit',O.sum(),'initial speeds',X[:,3].min(),X[:,3].max())
    nominal_trace=rollout(None,'raw',X,U)
    learned_trace=nnroll(list(np.load('data/fold201.npz').values()),X,U)
    for h in [1,5,15]:
        which=np.isfinite(Y[:,h-1,0])
        target=margin(Y[:,:h],G[:,:h]).min((1,2))
        score('stress_'+str(h),target,which,{k:margin(st[:,:h],G[:,:h]).min((1,2)) for k,st in [('mpc',nominal_trace),('mlp',learned_trace)]})
    score('stress_all',np.nanmin(margin(Y,G),axis=(1,2)),np.ones(len(X),bool),{k:margin(st,G).min((1,2)) for k,st in [('mpc',nominal_trace),('mlp',learned_trace)]})
    write('compare',cmp)
    print(*cmp[0])
    for row in cmp:print(*[round(i,5) if isinstance(i,float) else i for i in row.values()])
    for i in np.flatnonzero(v&(a['seed']==206)&(a['k']>=61)):
        print('Seed206',a['k'][i],n[i],np.array([mdl['mpc'][i],mdl['mlp'][i],actualmin[i],ss['gap'][i]]).round(3))
    details=[]
    for i in np.flatnonzero(v):
        details.append(dict(seed=seeds[i],step=a['k'][i],n=n[i],full=bool(full[i]),out=bool(p['flags'][i,0]),actual=actualmin[i],**{k:val[i] for k,val in mdl.items()}))
    write('windows',details)
if __name__=='__main__':report()
