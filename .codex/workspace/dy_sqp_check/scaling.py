import diffmpc_cbf_cp.dmcf_adad as core
import diffmpc_cbf_cp.base.batched_qp as qp
from variants import *
def scaled(Q,p,G,h,A,b,eps,maxIter):
    c=float(sys.argv[1])
    qp.history=[]
    x,y,z=qp.solve_qp(Q/c,p/c,G,h,A,b,eps/c,maxIter)
    return x,y*c,z*c
core.solve_qp=scaled
import os
qp.patience=int(os.environ.get("PATIENCE","12"))
@torch.no_grad()
def initial(k):
    x,p,cache=torch.load(f'orig_203_{k}.pt',weights_only=True)
    sol=solver('orig')
    sol._zeta_cache.copy_(cache)
    sol.calls=0
    sol.trace=[]
    sol._max_reg_nums=sol._max_iter_nums=1
    y,s=sol(x,SystemParams(p))
    print(k,'ok',int(s.item()!=8),'eq ineq stat comp dv',*[f'{v:.2g}' for v in sol.trace[0][1:6]],'iter',len(qp.history),'stale',qp.history[-1][1],flush=True)
    if k==61: print('history',qp.history)
if __name__=='__main__':
    if len(sys.argv)>2:
        test(61,sys.argv[2],1000)
    else:
        for k in [61,*range(64,78)]:initial(k)
