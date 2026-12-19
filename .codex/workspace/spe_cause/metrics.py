import json,glob,csv,os,math
import numpy as np
from shapely.geometry import Polygon
def rect(x,L,W):
 a=np.array([[1,1],[-1,1],[-1,-1],[1,-1]])*[L/2,W/2]
 c,s=np.cos(x[2]),np.sin(x[2])
 return Polygon(a@np.array([[c,s],[-s,c]])+x[:2])
def read(name):
 return [json.loads(l) for l in open(name+'.jsonl') if l.endswith('}\n')]
def details(row):
 x=row['x'];a=np.array(row['plan']);b=np.array(row['h'])
 pref=np.array(row['pref']);ps=np.ravel(row['ps'])
 e=a[:,0:2]-pref
 obj=(e**2).sum(1)+np.angle(np.exp(1j*(a[:,2]-ps)))**2+(a[:,3]-10.)**2;obj[-1]*=10
 veh=.5*np.square(np.maximum(.5-b[:,:3],0)).sum(1)
 road=.5*np.square(np.maximum(-b[:,3:],0)).sum(1)
 distances=[(rect(x,*row['ego_size']).distance(rect(v,*v[4:])),u) for u,v in row['before'].items()]
 gap,uid=min(distances,default=(1e3,None));j=row['ids'].index(uid) if uid else 0
 other=row['before'].get(uid,[1e3]*4)
 return dict(k=row['k'],status=row['status'],reg=row['reg'],iterations=row['iters'],progress=row['progress'],v=x[3],a=a[0,4],steer=a[0,5],x=x[0],y=x[1],yaw=x[2],gap=gap,front_x=other[0],front_y=other[1],front_v=other[3],uid=uid,track=obj.mean(),veh=veh.mean(),road=road.mean(),h=b[0,j],hmin=b[:,j].min(),p1=row['p1'][0][j],p2=row['p2'][0][j],s1=a[0,11+j],s2=a[0,6+j],sv=a[:14,[6,7,8,11,12,13]].max(),sr=a[:14,[9,10,14,15]].max(),p1_min=min(row['p1'][0][:3]),p2_min=min(row['p2'][0][:3]),gamma1=row['g'][0][j][0],gamma2=row['g'][0][j][1],lam1=row['dual'][0][5+j],lam2=row['dual'][0][j],dualroad=max(row['dual'][0][3:5]+row['dual'][0][8:]),dx_pred=a[1,0],dy_pred=a[1,1])
def save(p,items):
 with open(p,'w') as f:
  w=csv.DictWriter(f,fieldnames=items[0].keys());w.writeheader();w.writerows(items)
def calc(name):
 a=read(name);r=a[-1]
 if not (r['crash'] or r['out'] or r['success'] or len(a)==500):return
 ls=[details(t) for t in a]
 save('data/'+name+'.csv',ls)
 z={k:np.array([d[k] for d in ls]) for k in ls[0]}
 val=z['status']==1
 loss=(z['track']+z['veh']+z['road'])[val].mean()
 return dict(name=name,result='crash' if r['crash'] else 'out' if r['out'] else 'success' if r['success'] else 'cap',length=len(a),completion=r['progress'],loss=loss,fail=sum(~val),gap=z['gap'].min(),at=z['gap'].argmin(),gap_first=z['gap'][100:145].min(),gap_second=z['gap'][150:].min() if len(a)>150 else None,veh=z['veh'][val].mean(),road=z['road'][val].mean(),start_share=z['track'][:30].sum()/z['track'].sum(),brake_steps=(z['a']<0).sum(),a_min=z['a'].min(),min_p1=z['p1_min'].min(),max_s=z['sv'].max(),yellow=int(r['yellow']))
if __name__=='__main__':
 os.makedirs('data',exist_ok=True)
 ls=[]
 for path in sorted(glob.glob('*.jsonl')):
  r=calc(path[:-6])
  if r:
   ls.append(r);print(r['name'],r['result'],r['length'],round(r['loss'],6),r['fail'],round(r['gap_first'],4),r['brake_steps'])
 save('metrics.csv',ls)
