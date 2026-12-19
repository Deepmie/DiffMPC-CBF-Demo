import numpy as np,json
from stats import load
def check(a,b):
 x,y,psi,v,l,w=a[:6]
 X,Y,Yaw,V,L,W=b[:6]
 c,s=np.cos(psi),np.sin(psi)
 rot=np.array([[c,s],[-s,c]])
 dx,dy=rot@np.array([X-x,Y-y])
 c,s=np.cos(Yaw-psi),np.sin(Yaw-psi)
 ax=4.51/2+(np.sqrt(c*c+.001)*L+np.sqrt(s*s+.001)*W)/2
 by=1.852/2+(np.sqrt(s*s+.001)*L+np.sqrt(c*c+.001)*W)/2
 h=(dx/ax)**2+(dy/by)**2-1
 gaps=[abs(dx)-(l+abs(c)*L+abs(s)*W)/2,abs(dy)-(w+abs(s)*L+abs(c)*W)/2,
       abs(c*dx+s*dy)-(L+abs(c)*l+abs(s)*w)/2,abs(-s*dx+c*dy)-(W+abs(s)*l+abs(c)*w)/2]
 return np.r_[dx,dy,ax,by,h,max(gaps)]
truth=list(map(json.loads,open('trace_truth.jsonl')))
d=load('trace')
print('max error',max(t['err'] for t in truth))
for i,t in enumerate(truth):
 if i<111: continue
 j=next(j for j,y in enumerate(t['others']) if y[-1]==truth[-1]['others'][0][-1])
 a=t['ego'];b=t['others'][j]
 pred=np.array([check([*d['plan'][i,k],*a[4:6]],[*d['ob'][i,k,j],d['oyaw'][i,k,j,0],*b[3:6]]) for k in range(16)])
 real=check(t['nxt'],t['after'][j])
 raw=d['cbf'][i,:,j];sl=d['slack'][i,:,j]; h=d['h'][i,:,j]
 assert np.max(abs(h-pred[:,4]))<1e-3
 print(i+1,'hmin gapmin pre/gapnextPost | cbf min, Smax, psiErr',np.round([pred[:,4].min(),pred[:,5].min(),pred[1,5],real[-1],raw.min(),sl.max(),d['oyaw'][i,0,j,0]-b[2]],4))
print('actual geometry',real,'predicted geometry',pred[1]);print('planned gaps',pred[:,5].round(3))
print('term h',h.round(3),'slack',sl.round(5),'r',raw.round(5))
print('last gamma',d['gamma'][-1,0,0], 'first lower',h[1]-(1-d['gamma'][-1,0,0,0])*h[0])
print('slack nonzero',np.flatnonzero(d['slack'][:,:,:3].max((1,2))>1e-4)+1)
