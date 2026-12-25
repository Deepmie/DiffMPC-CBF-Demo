from train import *
@torch.no_grad()
def check(mode):
    ids=np.flatnonzero((ref[:,1:,:3].min((1,2))<0))
    net=build(len(ids),dev)
    net.load_state_dict(read(mode+'/update5.pt'))
    t,z,b,m,ok=solve(net,ids)
    np.savez(mode+'/conflict.npz',ids=ids,ok=ok.cpu().numpy(),m=m.cpu().numpy())
    print(mode,'N',int(ok.sum()),m[ok,:5].mean(0).cpu().numpy())
for mode in sys.argv[1:]:check(mode)
