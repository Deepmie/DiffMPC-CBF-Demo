from models import *
def feat(a,H):
    x=a['x'];z=a['z'][:,1:H+1];r=a['r'][:,1:H+1]
    ext=extended(x)
    h=margin(z,r)
    h0=margin(x,a['r'][:,0])
    yaw=wrap(z[...,2]-r[...,2])
    e0=wrap(x[:,2]-a['r'][:,0,2])
    u=a['z'][:,:H,4:6]
    delta=u[:,:,1]
    v=x[:,3]
    side=np.sign(h0[:,1]-h0[:,0])
    feats=[ext,h0,h0.min(1),e0,abs(e0),e0*side,h.min((1,2)),h.min(1),h[:,0],h[:,-1],h.mean(1),yaw[:,0],yaw[:,-1],abs(yaw[:,-1]),side,ext[:,1]*side,ext[:,2]*side,v*ext[:,2]*side,v*e0*side,u[:,0],u.mean(1),u[:,-1],delta*side[:,None],delta,abs(delta),delta**2,delta*v[:,None]*side[:,None],np.abs(delta).max(1),np.abs(delta).mean(1),np.abs(np.diff(np.c_[ext[:,3],delta],axis=1)).mean(1),wrap(r[:,-1,2]-r[:,0,2])]
    return np.column_stack(feats)
def evaldirect(a,p):
    res=[]
    V=a['valid']
    saved={}
    for target in ['actual','real']:
        yy=p[target];ref=a['r'][:,1:]
        for H in [1,3,5,10,15]:
            for truncated in [False,True] if H==15 else [False]:
                true=margin(yy[:,:H],ref[:,:H]).min(-1)
                if truncated:
                    lengths=np.isfinite(true).sum(1)
                    selected=V
                else:
                    lengths=np.full(len(true),H)
                    selected=V&np.isfinite(true[:,-1])
                tf=np.where(np.isfinite(true),true,np.inf).min(1)
                baseline=margin(p['mpc'][:,:H],ref[:,:H]).min((1,2))
                models={'mpc':baseline}
                fore=feat(a,H)
                ygap=tf-baseline
                corrected=np.zeros_like(tf)
                for seed in range(201,211):
                    train=selected&(a['seed']!=seed)
                    test=selected&(a['seed']==seed)
                    model=Ridge(fore[train],ygap[train],penalty=50.)
                    corrected[test]=baseline[test]+model(fore[test])
                models['gap']=corrected
                for key in ['nohist','prev','full','full10']:
                    models[key]=margin(p[key][:,:H],ref[:,:H]).min((1,2))
                if target=='actual' and H==15 and truncated:
                    dictobs={'true':tf,'length':lengths,**models}
                    np.savez('direct.npz',**dictobs)
                for name,ph in models.items():
                    res.append(dict(target=target,H=H,include_early=truncated,method=name,**metrics(ph[selected],tf[selected])))
    write('direct',res)
    print(*res[0])
    for row in res:
        if row['target']=='actual' and row['H'] in [1,5,15] or row['target']=='real' and row['H']==15:
            print(*(round(float(v),4) if isinstance(v,float) else v for v in row.values()))
if __name__=='__main__':evaldirect(load('base'),dict(np.load('preds.npz')))
