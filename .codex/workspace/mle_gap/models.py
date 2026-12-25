from common import *
def cv_traces():
    a=load('base'); b=load('slow')
    train={k:np.concatenate([a[k],b[k]]) for k in a}
    return a,train
def fit(data,keep,mode):
    x,y=data['x'][keep],data['y'][keep]
    u=data['z'][keep,0,4:6]
    target=local(x,y)-nominal(x,u)
    if mode=='full':
        target=np.c_[target,extended(y)[:,1:3]]
    return Ridge(model_inputs(extended(x),u,mode),target,penalty=1.)
def rollout(model,mode,x,controls):
    ext=extended(x); state=x[:,:4]; pred=[]
    for u in controls.transpose(1,0,2):
        loc=nominal(state,u)
        if model is not None:
            correction=model(model_inputs(ext,u,mode))
            loc=loc+correction[:,:4]
        state=global_xy(state,loc)
        ext=np.column_stack([state[:,3],correction[:,4:6] if mode=='full' else ext[:,1:3],u[:,1]])
        pred.append(state)
    return np.stack(pred,1)
def obs_open(test):
    ix={(s,k):i for i,(s,k) in enumerate(zip(test['seed'],test['k']))}
    y=np.full((len(ix),15,4),np.nan)
    flags=np.zeros((len(ix),3),bool)
    errs=[]
    for f in sorted(Path('data').glob('open*.jsonl')):
        for row in map(json.loads,open(f)):
            i=ix[row['seed'],row['k']]
            assert np.isnan(y[i]).all()
            y[i,:len(row['states'])]=np.array(row['states'])[:,:4]
            flags[i]=[row['out'],row['crash'],row['arrive']]
            errs.append([row['e0'],row['e1']])
    print('open data',len(errs),'max replay error',np.max(errs,0),'end flags',flags.sum(0))
    assert len(errs)==test['valid'].sum()
    return y,flags
def rolling(test):
    y=np.full_like(test['z'][:,1:,:4],np.nan)
    for j in range(15):
        ids=np.flatnonzero(test['seed'][:len(y)-j]==test['seed'][j:])
        y[ids,j]=test['y'][ids+j,:4]
    return y
def data_run():
    a,pool=cv_traces()
    actual,flags=obs_open(a)
    ctl=a['z'][:,:15,4:6]
    V=a['valid']
    real=rolling(a)
    preds={'mpc':a['z'][:,1:,:4].copy()}
    for mode in ['nohist','prev','full','full10']:
        out=np.zeros_like(real)
        for seed in range(201,211):
            keep=(a if mode=='full10' else pool)
            tr=(keep['seed']!=seed)&keep['valid']&~keep['crash']
            te=(a['seed']==seed)
            name='full' if mode=='full10' else mode
            model=fit(keep,tr,name)
            out[te]=rollout(model,name,a['x'][te],ctl[te])
        preds[mode]=out
    np.savez_compressed('preds.npz',**preds,actual=actual,real=real,flags=flags)
    return a,dict(**preds,actual=actual,real=real,flags=flags)
def eval_run(a,p):
    avalid=a['valid'];ref=a['r'][:,1:]
    z=p['mpc']
    res=[]
    for target in ['actual','real']:
        y=p[target]
        hy=margin(y,ref).min(2)
        for H in [1,3,5,10,15]:
            ok=avalid & np.isfinite(hy[:,H-1])
            for method,yp in p.items():
                if method in ['actual','real','flags']:continue
                h=margin(yp,ref).min(2)
                pos=np.linalg.norm(yp[ok,H-1,:2]-y[ok,H-1,:2],axis=1)
                yaw=abs(wrap(yp[ok,H-1,2]-y[ok,H-1,2]))*180/np.pi
                errv=abs(yp[ok,H-1,3]-y[ok,H-1,3])
                yy=hy[ok,:H].min(1); pred=h[ok,:H].min(1)
                res.append(dict(target=target,H=H,method=method,**metrics(pred,yy),node_mae=abs(h[ok,H-1]-hy[ok,H-1]).mean(),p_mae=pos.mean(),yaw_deg=yaw.mean(),dv_mae=errv.mean()))
    write('horizon',res)
    for row in res:
        if row['target']=='actual' and (row['H'] in [1,5,15] or row['method'] in ['mpc','full']):
            print(*(round(float(v),4) if isinstance(v,float) else v for v in row.values()))
if __name__=='__main__':
    a,p=data_run()
    print('target horizon method n mae bias p95optim danger miss false_alarm node_mae pos_mae yaw_deg_mae dv_mae')
    eval_run(a,p)
