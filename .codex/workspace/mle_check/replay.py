import torch, sys, math, csv
from mle.trainer import Trainer
sys.path.insert(0,'../mle10')
from analysis import read
tr=object.__new__(Trainer)
torch.set_default_dtype(torch.float64)
seq=read('../mle10/base')
N,B,T=500,10,16
zeros=lambda *shape:torch.zeros(N,B,*shape)
x,b,p,h,v=map(lambda n:zeros(T,n),(4,5,2,1,1))
ok=zeros().bool()
lens=torch.tensor([len(seq[i]) for i in range(201,211)])
for seed,rows in seq.items():
    i=seed-201
    for r in rows:
        k=r['k']
        if r['st']!='CONVERGED':continue
        ok[k,i]=True
        x[k,i]=torch.tensor(r['z'])[:,:4]
        b[k,i]=torch.tensor(r['b'])
        p[k,i]=torch.tensor(r['pref'])
        h[k,i,:,0]=torch.tensor(r['psi'])
        v[k,i,:,0]=torch.tensor(r['vr'])
assert ok.sum()==1733
cw=torch.ones(16,1)
cw[-1]=10
es,en,epsi=tr._get_lateral_error(x,p,h)
track=((es**2+en**2+epsi**2+(x[...,3:]-v)**2)*cw).mean((2,3))
# Inactive vehicle h is always 1. Outside valid steps assume no active vehicles.
vc=tr._step_risk(b[...,:3],.5,ok[...,None].expand(-1,-1,3))
rd=tr._step_risk(b[...,3:],.2)
def as_written(risk):
    return (.3*risk.mean(0)+.7*torch.stack([r.topk(int(l)).values.mean() for r,l in zip(risk.T,lens)])).mean()
def fixed(risk):
    return tr._get_risk_loss(risk,ok)
def line(tag,a,b,c):
    print(tag,'track,vc,rd,policy,weighted safety %',*[round(float(e),7) for e in [a,b,c,a+.5*(b+c),50*(b+c)/(a+.5*(b+c))]])
line('only fix shapes and args',(track.sum(0)*T/lens).mean(),as_written(vc),as_written(rd))
line('masked, per-scene, ceil top10%',tr._valid_mean(track,ok),fixed(vc),fixed(rd))
print('invalid slots',(~ok).sum().item(),'false road contribution to raw sum',float(rd[~ok].sum()/rd.sum()))
with open('replay.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow(['seed','episode_len','valid','risk_steps','road','share'])
    for i in range(B):
        risk=tr._get_risk_loss(rd[:,i:i+1],ok[:,i:i+1])
        row=[201+i,int(lens[i]),int(ok[:,i].sum()),int((rd[:,i][ok[:,i]]>0).sum()),round(float(risk),8),round(float(risk/(B*fixed(rd))),6)]
        writer.writerow(row)
        print(*row)
# Check padding and gradient exclusion with gaps and zero-valid columns
risk=torch.tensor([[0.,1.,100.],[4.,100.,200.],[500.,3.,300.],[2.,100.,100.]],requires_grad=True)
keep=torch.tensor([[1,1,0],[1,0,0],[0,1,0],[1,0,0]]).bool()
val=tr._get_risk_loss(risk,keep)
torch.testing.assert_close(val,torch.tensor(.3*2+.7*3.5))
val.backward()
assert not risk.grad[~keep].any()
torch.testing.assert_close(tr._valid_mean(risk,keep),torch.tensor(2.))
for t in (1,12,101):
    more=torch.full((t,3),float('nan'))
    torch.testing.assert_close(tr._get_risk_loss(torch.cat([risk,more]),torch.cat([keep,torch.zeros_like(more,dtype=torch.bool)])),val)
try:tr._get_risk_loss(risk,keep&False)
except ValueError:pass
else:raise AssertionError
print('padding, gradients, invalid-only, per-scene reduction OK')
