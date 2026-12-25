from probe import *
import csv
@torch.no_grad()
def audit():
    model=build(1,'cpu')
    t,p=batch(np.arange(len(d['k'])),'cpu')
    h=model._barrier(t['z'][...,:4],model.tcon(p['barrier'],'full'))
    torch.testing.assert_close(h,t['b'],rtol=1e-6,atol=1e-6)
    ref=torch.cat([t['pref'],t['psiref'],t['vref']],dim=-1)
    br=model._barrier(ref,model.tcon(p['barrier'],'full')).numpy()
    np.save('ref_b.npy',br)
    veh=br[:,1:,:3].min((1,2))
    road=br[:,1:,3:].min((1,2))
    r=(veh<0)|(road<0)
    warn=(veh<.5)|(road<.2)
    endpoint=(d['nleft'][:,1:,0]+d['nright'][:,1:,0]).min(1)<.01
    ids=np.ones_like(r)
    rows=[]
    for seed in list(range(201,211))+['all','all_valid','all_nonendpoint','valid_nonendpoint']:
        mask=d['seed']==seed if type(seed)==int else (ids if 'valid' not in seed else d['st']=='CONVERGED')&(~endpoint if 'nonendpoint' in seed else ids)
        def count(v):return int((mask&v).sum())
        rows.append(dict(seed=seed,n=int(mask.sum()),vehicle=count(veh<0),road=count(road<0),either=count(r),warning=count(warn),road_warn=count(road<.2),vehicle_warn=count(veh<.5),endpoint=count(endpoint),earliest5=count((br[:,1:6,:]<0).any((1,2))),MPC_below0=count((d['b'][:,1:,:]<0).any((1,2))),MPC_avoid=count(r&(d['b'][:,1:,:]>=0).all((1,2)))))
    print(*rows[0])
    for row in rows:print(*row.values())
    with open('reference.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':audit()
