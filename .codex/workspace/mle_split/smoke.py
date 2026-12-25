from probe import *
from mle.split_trainer import Trainer,split_backward
import tempfile,json
# One real MPC batch of fixed inputs including body-overlap references.
class Env:
    def __init__(self,idx):
        self.idx=idx
    def reset_async(self):pass
    def recv_step(self,*args):
        n=len(self.idx)
        return np.arange(n),None,None,np.ones(n,bool),np.zeros(n,bool),[dict(arrive_dest=False,out_of_road=False,crash=False,crash_vehicle=False,route_completion=0.) for _ in range(n)]
    def get_transitor_data_async(self,ids):pass
    def recv_transitor(self):
        return tuple(d[key][self.idx] for key in ['pref','psiref','nleft','nright','vref','pvc','psivc','lenvc','widvc','maskvc'])
    def get_ego_state_async(self,ids):pass
    def recv_egostate(self):return d['x'][self.idx]
    def ctrl2act_async(self,*args):pass
    def recv_ctrl2act(self):pass
    def step_async(self,*args):pass
def unit():
    a,b=[torch.nn.Linear(2,1) for _ in range(2)]
    y=a(torch.ones(1,2))*b(torch.ones(1,2))
    loss1=y.square().sum();loss2=(3-y).square().sum()
    ref1=torch.autograd.grad(loss1,tuple(a.parameters()),retain_graph=True)
    ref2=torch.autograd.grad(loss2,tuple(b.parameters()),retain_graph=True)
    split_backward(a,b,loss1,loss2)
    for p,g in zip(list(a.parameters())+list(b.parameters()),ref1+ref2):torch.testing.assert_close(p.grad,g)
    print('isolated autograd check passed')
def smoke(mode):
    idx=np.array([np.flatnonzero((d['seed']==seed)&(d['k']==k))[0] for seed,k in zip(range(201,211),[10,65,125,7,20,28,125,32,10,25])])
    net=build(10,'cuda:0')
    original=net.reset
    def reset():
        original()
        net._zeta_cache.copy_(torch.as_tensor(d['previous'][idx],device='cuda:0'))
    net.reset=reset
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        tr=Trainer(Env(idx),net,.1,1,10,1,5e-4,[1.,.5,.5],48,24,10,2.5,.2,500,201,10,201,10,torch.float64,torch.device('cuda:0'),tmp+'/train.txt',tmp+'/events',tmp+'/weights',loss_mode=mode,barrier_lr=5e-4)
        try:tr.train()
        finally:tr._writer.close()
        out=Path(tr._ckpt_path)
        assert len((out/'scenarios.jsonl').read_text().splitlines())==10
        first,updated=read(out/'best_rollout.pt'),read(out/'latest.pt')
        assert all(torch.equal(first[k],v) for k,v in init.items())
        assert all(torch.equal(updated[k],v) for k,v in init.items() if k.startswith('_dynamic'))
        assert all(torch.isfinite(v).all() for v in updated.values())
        change=[max((updated[k]-v).abs().max().item() for k,v in init.items() if k.startswith(name)) for name in ['_cost','_barrier']]
        print('passed',mode,change)
        assert min(change)>0
unit()
for mode in ['split','guarded']:smoke(mode)
