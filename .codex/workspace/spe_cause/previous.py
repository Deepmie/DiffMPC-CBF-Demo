import torch
from math import sqrt
def get(n):return torch.load(n+'.pt',weights_only=True,map_location='cpu')
def flat(q):return torch.cat([x.reshape(-1) for x in q])
names,gg=get('cold/gradients');init=get('safe_arrive')
s=init['optimizer']['state']
p0=init['state_dict']
m=flat(v['exp_avg'] for v in s.values());v=flat(u['exp_avg_sq'] for u in s.values())
def upd(g):
 return -5e-4*(.9*m+.1*g)/(1-.9**101)/(torch.sqrt((.999*v+.001*g*g)/(1-.999**101))+1e-8)
def cos(x,y):return float(x@y/(x.norm()*y.norm()))
for key in ['cold/full','second/full','ckpt_bst']:
 p1=get(key)['state_dict']
 d=flat(p1[n]-p0[n] for n in names)
 scale=-d*(1-.9**101)/.0005
 A=.1;B=.9*m-scale*1e-8
 C=.001/(1-.999**101);D=.999*v/(1-.999**101)
 aa=A*A-scale.square()*C
 bb=2*A*B
 cc=B.square()-scale.square()*D
 disc=bb.square()-4*aa*cc
 g1=(-bb+disc.clamp_min(0).sqrt())/(2*aa)
 g2=(-bb-disc.clamp_min(0).sqrt())/(2*aa)
 g=torch.where((upd(g1)-d).abs()<(upd(g2)-d).abs(),g1,g2)
 print(key,'max err',float((upd(g)-d).abs().max()),'norm',g.norm().item(),'delta momentum cos',cos(d,upd(g*0)),'relDiff',float((d-upd(g*0)).norm()/d.norm()),'largest abs relative',float((d-upd(g*0)).abs().max()))
 for idx in [0,4,8]:
  a=sum(p0[n].numel() for n in names[:idx]);b=a+sum(p0[n].numel() for n in names[idx:idx+4])
  print(idx,'d',float(d[a:b].norm()),'cos',cos(d[a:b],upd(g*0)[a:b]),'grad',float(g[a:b].norm()),'rel',float((d-upd(g*0))[a:b].norm()/d[a:b].norm()))
