from probe import *
@torch.no_grad()
def cases():
    seeds=[(210,110),(210,94),(210,109),(207,72),(207,128),(203,61)]
    ids=np.array([np.where((d['seed']==s)&(d['k']==k))[0][0] for s,k in seeds])
    for tag in ['initial','best','vh','maskfar']:
        dev='cuda:0'
        net=build(len(ids),dev)
        net.load_state_dict(weights('initial' if tag=='maskfar' else tag))
        t,pm=batch(ids,dev)
        if tag=='maskfar':
            far=t['b'][:,:,0:3].amin(1)>5.
            t['maskvc'][far]=0
        net._zeta_cache.copy_(t['previous'])
        z,status=net(t['x'],pm)
        z=torch.nn.functional.pad(z,(0,16*16-net._vardim)).view(-1,16,16)
        b=net._barrier(z[...,:4],net.tcon(pm['barrier'],'full'))
        ms=measure(z,b,t)
        g=net._gamma
        p1=b[:,1:]-(1-g[:,:,:,0])*b[:,:-1]
        p2=p1[:,1:]-(1-g[:,:-1,:,1])*p1[:,:-1]
        minp2=p2.amin(1)
        minb=b.amin(1)
        dist=(t['pvc']-z[:,:,:2].unsqueeze(2)).norm(dim=-1).amin(1)
        print(tag,'seed k status track min_rd a hMin[3] distMin[3] psi2Min[5] sumSlacks[5]')
        for i,(s,k) in enumerate(seeds):
            print(s,k,SQPStatus(status[i].item()).name,*[round(v,4) for v in ms[i,[0,1,5]].tolist()],minb[i,:3].cpu().numpy().round(2),dist[i].cpu().numpy().round(2),minp2[i].cpu().numpy().round(6),z[i,:14,6:11].sum(0).cpu().numpy().round(5))
        np.savez('case_'+tag+'.npz',b=b.cpu().numpy(),z=z.cpu().numpy(),g=g.cpu().numpy(),p1=p1.cpu().numpy(),p2=p2.cpu().numpy(),ids=ids)
if __name__=='__main__':cases()
