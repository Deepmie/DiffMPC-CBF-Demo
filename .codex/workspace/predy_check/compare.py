"""Compare single-step training options using disjoint environment IDs."""
from audit import data, args, MetaDriveDynamic, tau, y, report, windows, bike
import torch
import torch.nn.functional as F
from copy import deepcopy
from exp.system import MetaDriveCost

torch.set_num_threads(2)
train=data[data.env_id<7]
val=data[data.env_id==7]
test=data[data.env_id>=8]
ix=torch.tensor(train.index.to_numpy(copy=True))
vi=windows(15,val)
print('split',len(train),len(val),len(test))

def step(model,z):
    return model(z[:,None],({'hid':model._get_hidden(z,None)},{'hid':0}))[:,0]
def errors(pred,truth):
    e=pred-truth
    return torch.cat((e[:,:2], e[:,2:3].sin().atan2(e[:,2:3].cos()), e[:,3:6]),1)
@torch.no_grad()
def val15(model):
    x=tau[vi[:,0],:7]
    for j in range(15):
        x=step(model,torch.cat([x,tau[vi[:,j],7:]],1))
    return (x-y[vi[:,-1]])[:,:2].norm(dim=1).mean().item()

def fit(normalize):
    torch.manual_seed(42)
    MetaDriveCost(7,2,5,15,10.,torch.device("cpu"),torch.float64)  # match initialization order
    model=MetaDriveDynamic(*args)
    if normalize:
        # Normalize features and body-frame residuals using training data only.
        net=model.dymnet
        model.dymnet=torch.nn.Identity()
        feats=model._get_hidden(tau[ix],None)
        base=model(tau[ix,None],({},{}))[:,0]
        resid=errors(y[ix],base)
        c,s=tau[ix,2].cos(),tau[ix,2].sin()
        dx,dy=resid[:,0].clone(),resid[:,1].clone()
        resid[:,0],resid[:,1]=c*dx+s*dy,-s*dx+c*dy
        mu,sd=feats.mean(0),feats.std(0).clamp_min(1e-6)
        ym,ys=resid.mean(0),resid.std(0).clamp_min(1e-6)
        class Normalized(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net=net
            def forward(self,z):
                return self.net((z-mu)/sd)*ys+ym
        model.dymnet=Normalized()
        opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=1e-5)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,100)
    else:
        opt=torch.optim.Adam(model.parameters(),lr=5e-4)
    best=float('inf')
    for ep in range(100 if normalize else 200):
        batches=torch.randperm(len(ix)).split(512) if normalize else [torch.arange(len(ix))]
        for ids in batches:
            opt.zero_grad()
            if normalize:
                loss=F.smooth_l1_loss(net((feats[ids]-mu)/sd),(resid[ids]-ym)/ys,beta=.2)
            else:
                e=errors(step(model,tau[ix]),y[ix])
                loss=(e/e.new_tensor([1.,1.,.2,1.,.5,.5])).square().mean()
            loss.backward()
            opt.step()
        if normalize: sched.step()
        if (ep+1)%10==0:
            score=val15(model)
            if score<best:
                best=score
                best_ep=ep+1
                best_state=deepcopy(model.state_dict())
    print(normalize,'val last',score,'best',best,'epoch',best_ep)
    last=deepcopy(model)
    model.load_state_dict(best_state)
    return last.requires_grad_(False),model.requires_grad_(False)

if __name__=='__main__':
    a,b=fit(False)
    c,d=fit(True)
    report(test,{'base':lambda z:a(z[:,None],({},{}))[:,0],'bike':lambda z:bike(z[:,None],({},{}))[:,0],
                 'orig200':lambda z:step(a,z),'orig_val':lambda z:step(b,z),'norm100':lambda z:step(c,z),'norm_val':lambda z:step(d,z)})
    ix15=windows(15,test)
    in_bounds=((tau[ix15,7]>=-5.00001)&(tau[ix15,7]<=2.80001)).all(dim=1)
    for name,mdl in [('orig',b),('norm',d)]:
        x=tau[ix15[:,0],:7]
        for j in range(15):
            x=step(mdl,torch.cat([x,tau[ix15[:,j],7:]],1))
        dp=(x[:,:2]-y[ix15[:,-1],:2]).norm(dim=1)
        print(name,'>10m', (dp>10.).sum().item(),'max',dp.max().item(),'median',dp.median().item())
        print('within MPC accel limits',in_bounds.sum().item(),dp[in_bounds].mean().item(),dp[in_bounds].quantile(.95).item(),dp[in_bounds].max().item())
        print('worst rows',ix15[dp.argmax().item()],data.iloc[ix15[dp.argmax().item()]][['env_id','label','v','a','dlt']].round(3))
