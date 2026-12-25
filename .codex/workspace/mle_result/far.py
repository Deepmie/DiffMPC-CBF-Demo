from probe import *
@torch.no_grad()
def main():
    i=np.flatnonzero((d['seed']>=203)&(d['st']=='CONVERGED'))
    t,p=batch(i,'cpu')
    m=build(1,'cpu')
    x=t['z'][...,:4]
    valid=t['maskvc']>0
    dist=(t['pvc']-x[:,:,:2].unsqueeze(2)).norm(dim=-1).amin(1)
    print('t=0 gamma by minimum vehicle distance over reference plans')
    for tag in ['initial','best']:
        m.load_state_dict(weights(tag))
        g=m._barrier._get_gamma(x[:,:15],m.tcon(p['barrier'])[0])
        for lo,hi in [(0,10),(10,20),(20,40),(40,1e6)]:
            test=valid & (dist>=lo) & (dist<hi)
            print(tag,lo,hi,int(test.sum()),g[:,0,:3][test].mean(0).numpy())
    for tag in ['initial','best','vh']:
        r=np.load('case_'+tag+'.npz')
        print(tag,'gamma0',r['g'][0,0,:3,0],'min psi2',r['p2'][0,:,:3].min(0))
if __name__=='__main__':main()
