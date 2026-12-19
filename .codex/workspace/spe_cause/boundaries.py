import numpy as np,csv,glob,json
from metrics import read,save
def width(r):
 z=np.array(r['plan']);ref=np.array(r['pref']);yaw=np.ravel(r['ps']);dx,dy=(z[:,:2]-ref).T
 e=z[:,2]-yaw
 en=-np.sin(yaw)*dx+np.cos(yaw)*dy
 body=2.255*np.sqrt(np.sin(e)**2+.001)+.926*np.sqrt(np.cos(e)**2+.001)+.0375
 return np.array(r['h'])[:,3:]+(body[:,None]+np.stack([en,-en],axis=1))
def check(name):
 rows=read(name)
 vals=[]
 for r in rows:
  w=width(r)
  dip=np.minimum(w[:-2],w[2:])-w[1:-1]
  j,i=np.unravel_index(dip.argmax(),dip.shape); j+=1
  if dip.max()>1.5:vals.append(dict(name=name,k=r['k'],idx=j,direction=['left','right'][i],prev=w[j-1,i],here=w[j,i],following=w[j+1,i],steer=r['plan'][0][5],slack=max(t[9+i] for t in r['plan'][:14]),iters=r['iters']))
 return vals
if __name__=='__main__':
 import sys
 vals=[]
 for name in sys.argv[1:]:
  ds=check(name);vals.extend(ds);print(name,len(ds),[(d['k'],d['direction'][0],round(d['here'],2),round(d['slack'],2)) for d in ds if d['k']>=95][:12])
 if vals:save('dips.csv',vals)
