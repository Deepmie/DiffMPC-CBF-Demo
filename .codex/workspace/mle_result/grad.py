from probe import *
import math,csv
def run(tag):
    ids=select()
    dev='cuda:0'
    net=build(len(ids),dev)
    net.load_state_dict(weights(tag))
    net._dynamic.requires_grad_(False)
    t,pm=batch(ids,dev)
    net._zeta_cache.copy_(t['previous'])
    z,status=net(t['x'],pm)
    z=torch.nn.functional.pad(z,(0,16*16-net._vardim)).view(-1,16,16)
    b=net._barrier(z[...,:4],net.tcon(pm['barrier'],'full'))
    ms=measure(z,b,t)
    ok=(status==SQPStatus.CONVERGED.value)
    vals=[]
    for j in [0,4,3]:
        v=ms[:,j].reshape(8,12)
        ls=[]
        for x,mask in zip(v,ok.reshape(8,12)):
            y=x[mask]
            if y.numel():ls.append(y.mean() if j==0 else .5*(.3*y.mean()+.7*y.topk(math.ceil(y.numel()*.1)).values.mean()))
        vals.append(torch.stack(ls).mean())
    names=['track','0.5veh','0.5road']
    print('tag',tag,'sampled losses',[round(t.item(),5) for t in vals])
    par=[(n,p) for n,p in net.named_parameters() if p.requires_grad]
    gs=[torch.autograd.grad(l,[p for n,p in par],retain_graph=True) for l in vals]
    for group in ['_cost','_barrier.vhgm_net','_barrier.rdgm_net','']:
        g=torch.stack([torch.cat([v.flatten() for (n,p),v in zip(par,gr) if n.startswith(group)]) for gr in gs])
        u=torch.nn.functional.normalize(g)
        print(group or 'all','norm',g.norm(dim=1).detach().cpu().numpy().round(5),'cos of track vs veh, road',(u[1:]@u[0]).cpu().numpy().round(4))
if __name__=='__main__':
    for tag in ['initial','best']:run(tag)
