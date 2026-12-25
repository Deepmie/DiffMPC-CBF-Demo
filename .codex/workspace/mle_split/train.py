from probe import *
import math,time,json
from routing import split_backward
ref=np.load('ref_b.npy')
dev='cuda:0'
N=5
def sample(stage):
    test=stage<0
    keys=[201,202,209,210] if test else [203,204,205,206,207,208]
    group=24 if test else 12
    rng=np.random.default_rng(500+stage)
    ids=[]
    for seed in keys:
        ok=(d['seed']==seed)&(d['st']=='CONVERGED')&(d['k']>=30)
        idx=np.flatnonzero(ok)
        sel=[]
        # Sample four equally sized groups per scenario. Prefer conflicting
        # references, small predicted vehicle/road margins and random inputs.
        for score in [ref[idx,1:,:3].min((1,2)),d['b'][idx,1:,:3].min((1,2)),d['b'][idx,1:,3:].min((1,2))]:
            pool=[i for i in idx[np.argsort(score,kind='stable')] if i not in sel]
            sel+=rng.choice(pool[:group//2],size=group//4,replace=False).tolist()
        sel+=rng.choice([i for i in idx if i not in sel],size=group//4,replace=False).tolist()
        ids+=sel
    return np.array(ids),len(keys)
def solve(net,ids):
    net.reset()
    t,pm=batch(ids,dev)
    net._zeta_cache[:len(ids)].copy_(t['previous'])
    z,status=net(t['x'],pm)
    z=torch.nn.functional.pad(z,(0,16*16-net._vardim)).view(-1,16,16)
    b=net._barrier(z[...,:4],net.tcon(pm['barrier'],'full'))
    m=measure(z,b,t)
    ok=status==SQPStatus.CONVERGED.value
    return t,z,b,m,ok
def losses(t,z,b,m,ok,ids,B):
    # original per-scenario aggregation, ceil of top 10%
    def agg(x,tail=False):
        ls=[]
        for vec,mask in zip(x.reshape(B,-1),ok.reshape(B,-1)):
            y=vec[mask]
            if y.numel():ls.append(.3*y.mean()+.7*y.topk(math.ceil(y.numel()*.1)).values.mean() if tail else y.mean())
        return torch.stack(ls).mean()
    diff=z[:,:,:2]-t['pref']
    yaw=z[:,:,2]-t['psiref'][:,:,0]
    ww=z.new_ones((16,));ww[-1]=10
    obj=(diff.square().sum(-1)+torch.atan2(yaw.sin(),yaw.cos()).square()+(z[:,:,3]-t['vref'][:,:,0]).square())*ww
    # For an ablation only, stop tracking from the first reference warning.
    danger=(ref[ids,:,:3]<.5).any(2)|(ref[ids,:,3:]<.2).any(2)
    danger[:,0]=False
    keep=torch.as_tensor(danger.cumsum(1)==0,device=z.device)
    track=agg(m[:,0])
    masked=agg((obj*keep).mean(1))
    veh=agg(m[:,4],True)
    road=agg(m[:,3],True)
    return track,masked,veh,road
def run(mode):
    net=build(96,dev)
    net.load_state_dict(init)
    net._dynamic.requires_grad_(False)
    params=list(net._cost.parameters())+list(net._barrier.parameters())
    opt=torch.optim.Adam(params,lr=5e-4)
    folder=Path(mode);folder.mkdir(exist_ok=True)
    def record(tag,ids,m,ok,z,b):
        np.savez(folder/(tag+'.npz'),ids=ids,m=m.detach().cpu().numpy(),ok=ok.cpu().numpy(),z=z.detach().cpu().numpy(),b=b.detach().cpu().numpy(),g=net._gamma.detach().cpu().numpy())
    for i in range(N):
        ids,B=sample(i)
        opt.zero_grad(set_to_none=True)
        t,z,b,m,ok=solve(net,ids)
        track,masked,veh,road=losses(t,z,b,m,ok,ids,B)
        safety=.5*(veh+road)
        record(f'step{i}',ids,m,ok,z,b)
        if mode=='split':split_backward(net._cost,net._barrier,track,safety)
        elif mode=='guarded':split_backward(net._cost,net._barrier,masked,safety)
        elif mode=='joint':(track+safety).backward()
        elif mode=='masked':(masked+safety).backward()
        else:raise ValueError(mode)
        gn=[torch.nn.utils.clip_grad_norm_(module.parameters(),float('inf'),error_if_nonfinite=True).item() for module in (net._cost,net._barrier.vhgm_net,net._barrier.rdgm_net)]
        print(time.strftime('%T'),i,int(ok.sum()),'loss',[round(x.item(),6) for x in [track,masked,veh,road]],'norms',gn)
        opt.step()
        assert all(torch.isfinite(p).all() for p in params)
        assert all(torch.equal(v.cpu(),init[k]) for k,v in net.state_dict().items() if k.startswith('_dynamic'))
        torch.save({'state_dict':net.state_dict(),'updates':i+1},folder/f'update{i+1}.pt')
    with torch.no_grad():
        ids,B=sample(-1)
        t,z,b,m,ok=solve(net,ids)
        record('test',ids,m,ok,z,b)
        print(time.strftime('%T'),'test',int(ok.sum()),[round(x.item(),6) for x in losses(t,z,b,m,ok,ids,B)])
if __name__=='__main__':run(sys.argv[1])
