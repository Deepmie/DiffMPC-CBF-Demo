from train import *
def analyze():
    ids=np.flatnonzero((ref[:,1:,:3].min((1,2))<0))
    net=build(len(ids),dev)
    net.load_state_dict(init)
    net._dynamic.requires_grad_(False)
    t,z,b,m,ok=solve(net,ids)
    overlaps=np.load('overlap.npy')[ids,1:].any((1,2))
    groups={'cost':net._cost,'vh':net._barrier.vhgm_net,'rd':net._barrier.rdgm_net}
    parameters=[p for module in groups.values() for p in module.parameters()]
    flat=lambda gradients:torch.cat([g.flatten() for g in gradients])
    print('counts',len(ids),int(ok.sum()))
    np.savez('conflict.npz',ids=ids,ok=ok.detach().cpu().numpy(),m=m.detach().cpu().numpy())
    for name,q in [('body',overlaps),('ellipse',~overlaps),('all',np.ones(len(ids),bool))]:
        idx=ok&torch.as_tensor(q,device=dev)
        print('subset',name,'n',int(idx.sum()),'means',m[idx,:5].detach().mean(0).cpu().numpy())
        # Local gradients of mean tracking, safety and mean minimum h_v.
        vals=[m[idx,0].mean(),m[idx,4].mean(),m[idx,3].mean(),m[idx,2].mean()]
        grads=[torch.autograd.grad(v,parameters,retain_graph=True) for v in vals]
        lo=0
        for key,module in groups.items():
            hi=lo+len(list(module.parameters()))
            g=torch.stack([flat(gr[lo:hi]) for gr in grads])
            n=g.norm(dim=1)
            unit=torch.nn.functional.normalize(g)
            print(key,'norms [tr,veh,road,minh]',n.cpu().numpy().round(6),'cos(tr,veh)',round(float(unit[0]@unit[1]),4) if n[1]>1e-10 else None,'cos(-tr,minh)',round(float(-unit[0]@unit[3]),4))
            lo=hi
if __name__=='__main__':analyze()
