from probe import *
import csv
@torch.no_grad()
def run():
    r=np.load('ref_b.npy')
    hit=np.load('overlap.npy')
    ii=np.flatnonzero(r[:,1:,:3].min((1,2))<0)
    t,pm=batch(ii,'cpu')
    n=len(ii)
    model=build(n,'cpu')
    # Shared hot-start states from the exact solver reconstruction.
    model._bsz=n
    model._zeta.copy_(t['previous'])
    model._reconstruct(t['x'],pm)
    x=model._zeta[:,:15,:4]
    veh=r[ii,1:,:3].min(1).argmin(1)
    rows=[]
    for mode in ['initial','joint','split','masked','guarded']:
        if mode!='initial' and not Path(mode+'/update5.pt').exists(): continue
        model.load_state_dict(init if mode=='initial' else read(mode+'/update5.pt'))
        g=model._barrier._get_gamma(x,model.tcon(pm['barrier'])[0])
        gamma=g[torch.arange(n),0,veh].numpy()
        road=g[:,0,3:].mean(1).numpy()
        for group,chosen in [('body',hit[ii,1:].any((1,2))),('ellipse',~hit[ii,1:].any((1,2)))]:
            rows.append(dict(mode=mode,group=group,veh1=gamma[chosen,0].mean(),veh2=gamma[chosen,1].mean(),rd1=road[chosen,0].mean(),rd2=road[chosen,1].mean()))
    with open('gamma.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for row in rows: print(*[round(v,6) if type(v)!=str else v for v in row.values()])
if __name__=='__main__':run()
