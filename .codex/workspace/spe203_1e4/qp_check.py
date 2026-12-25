"""Replay the first failing SQP subproblem. Measure stationarity in original units."""
import torch
import numpy as np
import diffmpc_cbf_cp.dmcf_ado as impl
from check import read
from straight import params,model,save,SQPStatus

raw = impl.solve_qp

def residual(Q,p,G,h,A,b,x,y,z):
    x,y,z = x[0],y[0],z[0]
    Q,p,G,h,A,b = (a[0] for a in (Q,p,G,h,A,b))
    slack=h-G@x
    return dict(eq=float((A@x-b).abs().max()),ineq=float((-slack).relu().max()),
                stationarity=float((Q@x+p+A.T@y+G.T@z).abs().max()),
                comp=float((slack*z).abs().max()),dual=float((-z).relu().max()))

@torch.no_grad()
def main():
    seq=read('warm')
    m=model('199')
    m.reset()
    for r in seq[:58]:
        z,st=m.forward(m._tensor(r['x'])[None],params(m,r))
        np.testing.assert_allclose(z.cpu().numpy().reshape(16,16),r['z'],rtol=0,atol=1e-8)
    d=seq[58]
    init=m._zeta.clone()
    rows=[]
    for divisor in [1.,100.,1000.]:
        m.reset()
        m._zeta.copy_(init)
        def solver(Q,p,G,h,A,b,eps,it):
            x,y,z=raw(Q/divisor,p/divisor,G,h,A,b,eps/divisor,it)
            y,z=divisor*y,divisor*z
            # Undo row scaling to measure the same residual as the production QP check.
            gscale=torch.sqrt(m._Gv.square().sum(2)+m._qv.square()).clamp_min(1e-8)
            ascale=torch.sqrt(m._Av.square().sum(2)+m._bv.square()).clamp_min(1e-8)
            res=residual(Q,p,m._Gv,m._qv,m._Av,m._bv,x,y/ascale,z/gscale)
            rows.append(dict(divisor=divisor,reg=float(m._qp_regs[0]),**res))
            return x,y,z
        impl.solve_qp=solver
        start=len(rows)
        z,st=m.forward(m._tensor(d['x'])[None],params(m,d))
        print(divisor,SQPStatus(int(st[0])).name, len(rows)-start, z[0,4:6].tolist(),rows[-1])
        if divisor==1:
            np.testing.assert_allclose(z.cpu().numpy().reshape(16,16),d['z'],rtol=0,atol=1e-8)
        save('qp_check',rows)
    impl.solve_qp=raw

if __name__=='__main__': main()
