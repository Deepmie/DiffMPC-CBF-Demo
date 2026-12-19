import numpy as np,json,csv
from collections import Counter
from math import sin,cos,sqrt,dist
rows=list(map(json.loads,open('trace.jsonl')))
r=rows[-1]
print('terminal',len(rows),r['crash'],r['contacts'],r['ids'],r['next'],r['after'])
print('status',Counter(t['status'] for t in rows))
def geometry(x,p,y,l,w):
 dx,dy=p[0]-x[0],p[1]-x[1]
 a,b=cos(x[2]),sin(x[2])
 c,s=sqrt(cos(y-x[2])**2+.001),sqrt(sin(y-x[2])**2+.001)
 return ((a*dx+b*dy)/(2.255+(c*l+s*w)/2))**2+((-b*dx+a*dy)/(.926+(s*l+c*w)/2))**2-1
def save(name,rr):
 with open(name+'.csv','w') as f:
  out=csv.DictWriter(f,fieldnames=rr[0].keys());out.writeheader();out.writerows(rr)
details=[]; errors=[];allres=[]
for t in rows:
 k=t['k']
 x=np.array(t['plan']);h=np.array(t['h']);g=np.array(t['g'])
 p=h[1:]-(1-g[:,:,0])*h[:-1]
 q=p[1:]-(1-g[:-1,:,1])*p[:-1]
 slack=x[:14,6:]
 errors.append(abs(q-np.array(t['raw'])).max())
 allres.append((q+slack).min())
 for j,uid in enumerate(t['ids']):
  if not uid: continue
  v=t['before'][uid];vn=t['after'][uid]
  l,w=t['l'][j],t['w'][j]
  assert abs(geometry(x[0],t['p'][0][j],t['yaw'][0][j][0],l,w)-h[0,j])<1e-7
  d=dict(k=k,uid=uid,slot=j,status=t['status'],dist=dist(t['x'][:2],v[:2]),v=x[0,3],other_v=v[3],acc=x[0,4],steer=x[0,5],h=h[0,j],h1=h[1,j],hmin=h[:,j].min(),gamma1=g[0,j,0],gamma2=g[0,j,1],psi1=p[0,j],psi2=q[0,j],slack=slack[0,j],relaxed=q[0,j]+slack[0,j],next_pred=p[1,j],min_psi1=p[:,j].min(),min_psi2=q[:,j].min(),j_min_psi2=q[:,j].argmin(),max_slack=slack[:,j].max(),pos_err=dist(x[1,:2],t['next'][:2]),obs_err=dist(t['p'][1][j],vn[:2]),yaw_err=np.arctan2(sin(t['yaw'][0][j][0]-v[2]),cos(t['yaw'][0][j][0]-v[2])),h_pose=geometry(t['x'],v,v[2],l,w),next_h_pose=geometry(t['next'],vn,vn[2],l,w),collision=t['crash'])
  details.append(d)
lookup={(d['k'],d['uid']):d for d in details}
for d in details:
 k,u=d['k'],d['uid'];n=lookup.get((k+1,u))
 d.update(next_replanned=None,gap=None,h2_change=None,h1_effect=None,gamma_effect=None)
 if n:
  j=d['slot'];g=rows[k]['g'][1][j][0]
  d.update(next_replanned=n['psi1'],gap=n['psi1']-d['next_pred'],h2_change=n['h1']-rows[k]['h'][2][j],h1_effect=-(1-g)*(n['h']-d['h1']),gamma_effect=(n['gamma1']-g)*n['h'])
  assert abs(d['gap']-d['h2_change']-d['h1_effect']-d['gamma_effect'])<1e-9
print('identity max',max(errors),'min relaxed',min(allres))
save('vehicles',details)
uid=r['ids'][0]
a=[d for d in details if d['uid']==uid]
save('target',a)
for group in (details,a):
 print('group',len(group))
 for name in ('min_psi2','min_psi1','psi2','psi1','hmin','h','relaxed'):
  v=[d for d in group if d[name]<-1e-5]
  print(name,len(v),[(d['k'],d['slot'],round(d[name],6)) for d in v[:7]],'min',min(d[name] for d in group))
print('first seen',a[0]['k'])
keys='k slot dist v other_v acc steer h h1 hmin psi1 psi2 slack relaxed next_pred next_replanned gap max_slack'.split()
print(*keys)
for d in a[-18:]:print(*(round(d[y],5) if d[y]!=None else None for y in keys))
from math import atan,tan
def motion(x,delta):
 b=atan(.5*tan(delta))
 return [x[0]+.1*x[3]*cos(x[2]+b),x[1]+.1*x[3]*sin(x[2]+b),x[2]+.1*x[3]*sin(b)/2.255]
assert any(uid in rec[:2] and rec[-1]<0 for rec in r['contacts'])
for d in a:
 k=d['k'];j=d['slot'];z=rows[k];n=lookup.get((k+1,uid))
 d.update(psi1_executed=None,psi2_executed=None,shifted_acc=z['plan'][1][4],shifted_steer=z['plan'][1][5],replan_steer=None,dp=None,dyaw=None,dv=None,dother=None,dsteer=None,dgamma=None,prev_control_psi1=None)
 if not n:continue
 m=lookup.get((k+2,uid));j2=n['slot'];z2=rows[k+1]
 d['psi1_executed']=n['h']-(1-d['gamma1'])*d['h']
 if m:d['psi2_executed']=m['h']-(1-n['gamma1'])*n['h']-(1-d['gamma2'])*d['psi1_executed']
 def calc(x,delta,data=z,jj=j,idx=1,g=z['g'][1][j][0]):
  def fun(x,t):return geometry(x,data['p'][t][jj],data['yaw'][t][jj][0],data['l'][jj],data['w'][jj])
  return fun(motion(x,delta),idx+1)-(1-g)*fun(x,idx)
 x=z['plan'][1][:4];y=z2['x']
 u=d['shifted_steer'];d['replan_steer']=n['steer']
 vals=[calc(y[:i]+x[i:],u) for i in (0,2,3,4)]
 vals+=[calc(y,u,z2,j2,0),calc(y,n['steer'],z2,j2,0),calc(y,n['steer'],z2,j2,0,n['gamma1'])]
 d['prev_control_psi1']=vals[4]
 for field,value in zip(['dp','dyaw','dv','dother','dsteer','dgamma'],np.diff(vals)):d[field]=value
 if k>=120:print('step',k,'sequential',np.round(vals,6),'error',vals[0]-d['next_pred'],vals[-1]-n['psi1'])
 if abs(vals[0]-d['next_pred'])>1e-4 or abs(vals[-1]-n['psi1'])>1e-4:print('check dynamic residual',k)
save('target',a)
for f in ('psi1_executed','psi2_executed'):
 v=[(d['k'],round(d[f],5)) for d in a if d[f]!=None and d[f]<-1e-5]
 print(f,v)
for d in a[-9:]: print(d['k'],*(d[y] for y in ('psi2','slack','max_slack','psi1_executed','psi2_executed')))
