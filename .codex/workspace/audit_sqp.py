"""Deterministic solver-only audit; no MetaDrive simulator is launched."""
import json, argparse
from pathlib import Path
import torch
from diffmpc_cbf_cp import ParallelDiffMPCBF
from metadrive_parallel.system import MetaDriveCost, MetaDriveDynamic, MetaDriveBarrier

def make(seed=42, T=5, B=4):
    torch.manual_seed(seed)
    dt=torch.float64; dev=torch.device('cpu'); nx=4; nu=2; nb=5
    cost=MetaDriveCost(nx,nu,nb,T,B,10.,dev,dt)
    dyn=MetaDriveDynamic(nx,nu,T,4.51,.1,1e-3,dev,dt)
    bar=MetaDriveBarrier(nx,nu,nb,T,4.51,1.852,1e-3,dev,dt)
    m=ParallelDiffMPCBF(nx,nu,nb,T,B,cost,dyn,bar,torch.tensor([-5.,-.785],dtype=dt),torch.tensor([5.,.785],dtype=dt),dtype=dt)
    x=torch.zeros(B,4,dtype=dt); x[:,1]=torch.linspace(-.5,.5,B); x[:,2]=torch.linspace(-.1,.1,B); x[:,3]=torch.linspace(5,12,B)
    pref=torch.zeros(B,T+1,2,dtype=dt); pref[:,:,0]=torch.arange(T+1,dtype=dt)
    psi=torch.zeros(B,T+1,1,dtype=dt)
    pvc=torch.zeros(B,T+1,3,2,dtype=dt); pvc[:,:,:,0]=torch.tensor([8.,18.,30.]); pvc[:,:,:,1]=torch.tensor([0.,3.5,-3.5])
    params={'cost':{'pref':(pref,0),'psiref':(psi,0),'vref':(10.,None)}, 'barrier':{'pref':(pref,0),'psiref':(psi,0),'pvc':(pvc,0),'psivc':(torch.zeros(B,T+1,3,1,dtype=dt),0),'lenvc':(torch.full((B,3),4.5,dtype=dt),0),'widvc':(torch.full((B,3),1.85,dtype=dt),0),'maskvc':(torch.ones(B,3,dtype=dt),0),'gamma':(.2,None),'nleft':(torch.full((B,T+1,1),3.5,dtype=dt),0),'nright':(torch.full((B,T+1,1),3.5,dtype=dt),0)}}
    return m,x,params

def run(seed,T):
    m,x,p=make(seed,T); calls=[]; original=m._solve_qp_subproblem
    def solve(z,x,p):
        try:
            d,y,l=original(z,x,p)
        except Exception:
            torch.save({'Q':m._Qv+m._qp_regs[:,None,None]*torch.eye(m._vardim),'p':m._pv,'G':m._Gv,'h':m._qv,'A':m._Av,'b':m._bv},Path(__file__).parent/f'failed_qp_{seed}.pt')
            raise
        stat=(m._pv+torch.einsum('bij,bi->bj',m._Av,y)+torch.einsum('bij,bi->bj',m._Gv,l)).abs().amax(-1)
        calls.append({'step':d.abs().amax(-1).tolist(),'stat':stat.tolist(),'reg':m._qp_regs.tolist()})
        return d,y,l
    m._solve_qp_subproblem=solve
    out={'seed':seed,'T':T}
    try:
        z,s=m(x,p); out.update(status=s.tolist(),qp_calls=len(calls),last=calls[-1])
    except Exception as e: out.update(error=str(e),qp_calls=len(calls),last=calls[-1] if calls else None)
    return out

if __name__=='__main__':
    torch.set_num_threads(1)
    a=argparse.ArgumentParser(); a.add_argument('--T',type=int,default=5); a.add_argument('--out',default='audit_results.json'); args=a.parse_args()
    results=[]
    for seed in [0,1,42]:
        result=run(seed,args.T); results.append(result); print(json.dumps(result),flush=True)
    (Path(__file__).parent/args.out).write_text(json.dumps(results,indent=2))
