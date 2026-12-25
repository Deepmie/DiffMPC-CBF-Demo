"""Only for diagnosis. Rescale QP objective, undo dual scaling before the original KKT checks."""
import sys
import diffmpc_cbf_cp.dmcf_ado as impl
from run import run

if __name__=='__main__':
    raw=impl.solve_qp
    divisor=float(sys.argv[3])
    def solver(Q,p,G,h,A,b,eps,it):
        x,y,z=raw(Q/divisor,p/divisor,G,h,A,b,eps/divisor,it)
        return x,y*divisor,z*divisor
    impl.solve_qp=solver
    run(sys.argv[1],sys.argv[2])
