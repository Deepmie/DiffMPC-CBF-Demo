import numpy as np,sys
def compare(a,b):
 def read(f):return np.genfromtxt('data/'+f+'.csv',delimiter=',',names=True)
 x,y=read(a),read(b)
 N=min(len(x),len(y));x=x[:N];y=y[:N]
 print(a,b,N)
 for key,thresholds in [('steer',[.001,.01,.05,.1]),('a',[.01,.1,.5]),('yaw',[.001,.01,.05]),('v',[.01,.1,.5]),('pos',[.001,.01,.05,.1,.5,1.]),('p1',[.05,.25])]:
  err=np.hypot(x['x']-y['x'],x['y']-y['y']) if key=='pos' else abs(x[key]-y[key])
  print(key,[int(np.where(err>t)[0][0]) if np.any(err>t) else '-' for t in thresholds],int(err.argmax()),round(err.max(),4))
 for k in [55,65,68,71,78,85,90,94,98,102,105,110,112,114,115,116,117,118,120,122,124,126,128,130,150,182,191]:
  if k>=N:break
  def pack(r):return ' '.join(str(round(float(r[field][k]),3)) for field in ['a','steer','v','gap','p1','p2','sv','sr','lam1','dualroad'])
  print(k,pack(x),'|',pack(y))
if __name__=='__main__':compare(*sys.argv[1:3])
