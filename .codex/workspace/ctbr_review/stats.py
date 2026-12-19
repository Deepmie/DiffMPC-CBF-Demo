import numpy as np,json,sys
from collections import Counter
def load(file):
 rows=[json.loads(line) for line in open(file+'.jsonl') if line.endswith('}\n')]
 return {k:np.array([r[k] for r in rows]) for k in rows[0]}
def stat(f):
 d=load(f)
 n=len(d['t']);print(f,n,d['info'][-1],Counter(d['status']))
 h=d['h'][:,:,:3];s=d['slack'][:,:,:3];r=d['cbf'][:,:,:3]
 e=d['plan'][:,:,:2]-d['ref']
 obj=(e**2).sum(2)+(d['plan'][:,:,3]-10)**2+np.angle(np.exp(1j*(d['plan'][:,:,2]-d['yaw'][:,:,0])))**2
 obj[:,-1]*=10
 safe=(d['h'].clip(max=0)**2).sum(2)
 for i in [30,80,n]:
  if i>n:continue
  print(i,'obj/safe/total',obj[:i].mean(),safe[:i].mean(),(obj+safe)[:i].mean())
 for k,m in dict(seen=d['mask'].sum(1)>0,slack=s.max((1,2))>1e-4,badplan=h.min((1,2))<0,badnow=h[:,0].min(1)<0,fail=d['status']!=1).items():
  print(k,m.sum(),np.flatnonzero(m)[:8]+1)
 print('k status v a delta | nearest x y | h0 h1 minH time | minCBF slack max minrelaxed | gamma')
 for i in range(n):
  if i%10!=9 and i<n-10 and d['status'][i]==1: continue
  x,y,psi,v=d['state'][i]
  l=(d['ob'][i,0,0]-[x,y])@np.array([[np.cos(psi),-np.sin(psi)],[np.sin(psi),np.cos(psi)]])
  print(i+1,d['status'][i],np.round([v,*d['u'][i],*l,h[i,0,0],h[i,1,0],h[i].min(),h[i].argmin()//3,r[i].min(),s[i].max(),(s[i]+r[i]).min(),*d['gamma'][i,0,0]],4))
if __name__=='__main__':
 for f in sys.argv[1:]:stat(f)
