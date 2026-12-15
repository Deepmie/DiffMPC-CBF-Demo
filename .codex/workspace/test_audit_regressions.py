import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from diffmpc_cbf_cp.diffmpc_cbf_parallel import ParallelDiffMPCBF

class AuditTests(unittest.TestCase):
    def fake_problem(self):
        dt=torch.float64
        o=SimpleNamespace(_bsz=2,_vardim=1,_T=1,_nx=1,_ng=1,_qp_config=[{'eps':1e-5,'maxIter':20}]*2)
        o._Qv=torch.ones(2,1,1,dtype=dt); o._pv=-torch.ones(2,1,dtype=dt)
        o._Av=torch.zeros(2,2,1,dtype=dt); o._bv=torch.zeros(2,2,dtype=dt)
        o._Gv=torch.zeros(2,1,1,dtype=dt); o._qv=torch.ones(2,1,dtype=dt)
        o._qp_regs=torch.zeros(2,dtype=dt); o._cQI=torch.eye(1,dtype=dt)
        o._dveq=o._dvneq=None
        o._zeros=lambda *s:torch.zeros(*s,dtype=dt); o._ones=lambda *s:torch.ones(*s,dtype=dt)
        o._arange=lambda a,b:torch.arange(a,b)
        for name in ['_update_zero_order_term','_update_one_order_term','_update_two_order_term','_get2Dview']:
            setattr(o,name,lambda *a:None)
        return o

    def test_retry_preserves_order_and_gradient(self):
        o=self.fake_problem(); calls=[]
        first=torch.tensor([[1.],[0.]],dtype=torch.float64,requires_grad=True)
        second=torch.tensor([[1.]],dtype=torch.float64,requires_grad=True)
        def factory(**kwargs):
            def solve(Q,p,G,h,A,b):
                calls.append(len(Q)); d=first if len(calls)==1 else second
                return d,torch.zeros(len(Q),2,dtype=Q.dtype),torch.zeros(len(Q),1,dtype=Q.dtype)
            return solve
        with patch('diffmpc_cbf_cp.diffmpc_cbf_parallel.QPFunction',factory):
            d,_,_=ParallelDiffMPCBF._solve_qp_subproblem(o,None,None,None)
        self.assertEqual(calls,[2,1]); self.assertEqual(d.tolist(),[[1.],[1.]])
        d.sum().backward(); self.assertEqual(first.grad.tolist(),[[1.],[0.]]); self.assertEqual(second.grad.tolist(),[[1.]])

    def test_no_empty_batch_retry(self):
        o=self.fake_problem(); calls=[]
        def factory(**kwargs):
            def solve(Q,p,G,h,A,b):
                calls.append(len(Q)); return torch.ones(len(Q),1,dtype=Q.dtype),torch.zeros(len(Q),2,dtype=Q.dtype),torch.zeros(len(Q),1,dtype=Q.dtype)
            return solve
        with patch('diffmpc_cbf_cp.diffmpc_cbf_parallel.QPFunction',factory):
            ParallelDiffMPCBF._solve_qp_subproblem(o,None,None,None)
        self.assertEqual(calls,[2])

    def test_existing_kkt_accepts_nonstationary_point(self):
        o=self.fake_problem(); o._pv[:]=.5; o._qp_regs[:]=1000
        y=torch.zeros(2,2,dtype=torch.float64); l=torch.zeros(2,1,dtype=torch.float64)
        d=-o._pv/1001
        kkt,stat=ParallelDiffMPCBF._check_nlp_kkt(o,y,l,d)
        self.assertTrue(kkt.all()); self.assertLess(d.abs().max(),1e-3)
        self.assertEqual(o._pv.abs().max(),.5)

if __name__=='__main__': unittest.main()
