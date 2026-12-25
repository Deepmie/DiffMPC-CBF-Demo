from train import *
with torch.no_grad():
    ids,B=sample(-1)
    net=build(96,dev)
    net.load_state_dict(init)
    t,z,b,m,ok=solve(net,ids)
    np.savez('initial/test.npz',ids=ids,m=m.cpu().numpy(),ok=ok.cpu().numpy(),z=z.cpu().numpy(),b=b.cpu().numpy(),g=net._gamma.cpu().numpy())
    print('initial',int(ok.sum()),[round(x.item(),6) for x in losses(t,z,b,m,ok,ids,B)])
