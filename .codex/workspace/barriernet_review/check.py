import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from types import SimpleNamespace
from diffmpc_cbf_cp.system import Barrier
from diffmpc_cbf_cp import ParallelDiffMPCBF, SystemParams
from metadrive_parallel.system import MetaDriveCost,MetaDriveDynamic,MetaDriveBarrier

torch.set_num_threads(1); torch.manual_seed(3); dtype=torch.float64
out={}
# Time-varying recurrence: expected [(.7*.8), -(.7+.6), 1].
o=SimpleNamespace(_bsz=1,_T=3,_m=2,_nb=1,_zeros=lambda *s:torch.zeros(*s,dtype=dtype))
g=torch.tensor([[[[.2,.3]],[[.4,.5]]]],dtype=dtype)
out['weight_current']=Barrier.get_highorder_weight(o,g).tolist()
out['weight_expected_first']=[.56,-1.3,1.]

B,T,m,nx,nu,nb=2,4,2,4,2,3; dev=torch.device('cpu')
ct=MetaDriveCost(nx,nu,nb,T,B,10.,dev,dtype)
dy=MetaDriveDynamic(nx,nu,T,4.51,.1,.001,dev,dtype)
br=MetaDriveBarrier(nx,nu,nb,T,m,B,4.51,1.852,.001,dev,dtype)
s=ParallelDiffMPCBF(nx,nu,nb,T,m,B,ct,dy,br,torch.tensor([-5.,-.7],dtype=dtype),torch.tensor([5.,.7],dtype=dtype),dtype=dtype)
pref=torch.zeros(B,T+1,2,dtype=dtype); psi=torch.zeros(B,T+1,1,dtype=dtype)
p=SystemParams({'cost':{'pref':(pref,0),'psiref':(psi,0),'vref':(10.,None)},'barrier':{'pref':(pref,0),'psiref':(psi,0),'pvc':(torch.ones(B,T+1,1,2,dtype=dtype)*10,0),'psivc':(torch.zeros(B,T+1,1,1,dtype=dtype),0),'lenvc':(torch.ones(B,1,dtype=dtype)*4.5,0),'widvc':(torch.ones(B,1,dtype=dtype)*1.85,0),'maskvc':(torch.ones(B,1,dtype=dtype),0),'gamma':(.2,None),'nleft':(torch.ones(B,T+1,1,dtype=dtype)*3.5,0),'nright':(torch.ones(B,T+1,1,dtype=dtype)*3.5,0)}})
x=torch.zeros(B,nx,dtype=dtype);x[:,3]=5
try:
    with torch.no_grad():s._reconstruct(x,p)
    s._perception(s._zeta[...,:nx],p)
    out['perception']='ok'
except Exception as e:out['perception']=type(e).__name__+': '+str(e)
# Assemble W independently with long indices, bypass any index type issue.
w=s._brwt; idx=torch.arange(s._Tm)[:,None]+torch.arange(m+1)[None,:]
s._brwtv=torch.zeros(B,s._Tm,nb,T+1,dtype=dtype).scatter(-1,idx[None,:,None,:].expand_as(w),w)
prep=s._prepare_terms(s._zeta,p,(0,1,2))
s._update_zero_order_term(s._zeta,x,prep[0]['dynamic'],prep[0]['barrier'])
try:s._update_one_order_term(s._zeta,prep[1]['cost'],prep[1]['dynamic'],prep[1]['barrier']);out['one_order']='ok'
except Exception as e:out['one_order']=type(e).__name__+': '+str(e)
try:s._update_two_order_term(s._zeta,prep[2]['cost'],prep[2]['dynamic'],prep[2]['barrier'],s._dveq,s._dvneq);out['two_order']='ok'
except Exception as e:out['two_order']=type(e).__name__+': '+str(e)
# Supply missing legacy flags only to inspect matrix algebra.
s._first_one=True;s._first_two=True
s._update_one_order_term(s._zeta,prep[1]['cost'],prep[1]['dynamic'],prep[1]['barrier'])
expected_J=-torch.einsum('btjk,bkjn->btjkn',s._brwtv,prep[1]['barrier'])
out['G_vs_expected_max_error']=(s._G[:,:s._Tm,:nb,:,:nx]-expected_J).abs().max().item()
wb=torch.einsum('btjk,bkj->btj',s._brwtv,prep[0]['barrier'])
out['q_vs_expected_max_error']=(s._q[:,:s._Tm,:nb]-(wb+s._zeta[:,:s._Tm,s._ntau:])).abs().max().item()
out['tail_q_nonneg']=s._q[:,s._Tm:,s._nd:].tolist()
out['tail_slack']=s._zeta[:,s._Tm:T,s._ntau:].tolist()
out['tail_G_nonzero']=int(torch.count_nonzero(s._G[:,s._Tm:,:nb]).item())
# Independently confirm raw WG J assembly itself (apart from sign) is correct.
out['G_vs_positive_WJ_error']=(s._G[:,:s._Tm,:nb,:,:nx]+expected_J).abs().max().item()
# In-place SQP update modifies the input saved by the perception Linear layer.
hid=p.getps('dynamic')['hid']
with torch.no_grad():s._zeta.add_(.001)
try:hid.sum().backward();out['dynamic_perception_backward']='ok'
except Exception as e:out['dynamic_perception_backward']=type(e).__name__+': '+str(e)
# Prove QP return detaches, independently of SQP status and actual numerical solve.
from unittest.mock import patch
s._zeta=s._zeta.detach().clone();s._get2Dview()
s._qp_regs=s._ones(B)*.1
leaf=torch.zeros(B,s._vardim,dtype=dtype,requires_grad=True)
def fake_factory(**kw):
    def solve(Q,p,G,h,A,b):return leaf,torch.zeros_like(b),torch.zeros_like(h)
    return solve
with patch('diffmpc_cbf_cp.diffmpc_cbf_parallel.QPFunction',fake_factory):
    d,_,_,ok=s._solve_qp_subproblem(s._zeta,x,p)
    out['returned_qp_step_requires_grad']=d.requires_grad
out['gamma_initial_constant']=float((g:=br._get_gamma(s._zeta[:,:s._Tm,:nx],s._tcon(p.get('barrier'),'taobao')[0])).max()-g.min())
print(json.dumps(out,indent=2));(Path(__file__).parent/'results.json').write_text(json.dumps(out,indent=2))
# Check whether steering already appears in b(x_{t+1}).
tau=torch.cat((x[:,None,:],torch.zeros(B,1,nu,dtype=dtype)),dim=-1)
p0=SystemParams()
next_x=dy.forward(tau,s._tcon(p0.get('dynamic'),0))
Jf=dy.forward(tau,s._tcon(p0.get('dynamic'),0),order=1)
Jb=br.forward(next_x,s._tcon(p.get('barrier'),1),order=1)
out['db_next_du']=(Jb@Jf)[...,nx:].detach().tolist()
print('db_next_du:',out['db_next_du'])
(Path(__file__).parent/'results.json').write_text(json.dumps(out,indent=2))
