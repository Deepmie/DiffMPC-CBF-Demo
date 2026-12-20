from pathlib import Path
import numpy as np
import csv,json
from collections import defaultdict

def read(p):
 groups=defaultdict(list)
 for line in p.read_text().splitlines():
  try:r=json.loads(line)
  except json.JSONDecodeError: continue
  groups[r['seed']].append(r)
 return groups
def summary(tag,r):
 last=r[-1]
 for i,v in enumerate(r):assert i==v['k']
 keep=np.array([v['valid'] for v in r])
 ls=np.array([v['loss'] for v in r])
 lt,lv,lr=ls[keep].mean(0)
 result='crash' if last['crash'] else 'out' if last['out_of_road'] else 'safe' if last['arrive_dest'] else 'unfinished'
 l1=np.array([v['h1'] for v in r])
 pos=np.array([v['actual'] for v in r])
 pred=np.array([v['next'] for v in r])
 err=pos-pred
 u=np.array([v['u'] for v in r])
 q=np.abs(np.arctan2(np.sin(err[:,2]),np.cos(err[:,2])))
 return dict(tag=tag,seed=last['seed'],result=result,n=len(r),valid=sum(keep),completion=last['completion'],track=lt,vehicle=lv,road=lr,total=lt+lv+lr,early_frac=ls[:30][keep[:30],0].sum()/ls[keep,0].sum(),late_track=ls[30:][keep[30:],0].mean(),veh_active=sum(ls[keep,1]>0),road_active=sum(ls[keep,2]>0),terminal_valid=keep[-1],yellow=last['yellow'],white=last['white'],h1_v=min(l1[-1,:3]),h1_r=min(l1[-1,3:]),hmin_v=last['hmin'][0],hmin_r=last['hmin'][1],max_slack_last=max(last['smax']),yaw_error_p95=np.quantile(q,.95),position_error_p95=np.quantile(np.linalg.norm(err[:,:2],axis=1),.95),acc_cmd10=u[:10,0].mean(),acc_actual10=(pos[9,3]-r[0]['x'][3]),brakes=sum(u[:,0]<-.1),speed_end=last['x'][3],acc_end=u[-1,0],steer_end=u[-1,1])
def compare(x,y):
 a=np.array([v['x'] for v in x])
 b=np.array([v['x'] for v in y])
 n=min(len(a),len(b))
 dist=np.linalg.norm(a[:n,:2]-b[:n,:2],axis=1)
 print('first k >1/10/50 cm and max',*[next(iter(np.where(dist>threshold)[0]),'-') for threshold in [.01,.1,.5]],dist.max())
if __name__=='__main__':
 rows=[]
 for f in sorted([*Path('.').glob('mle*.jsonl'), *Path('.').glob('spe*.jsonl')]):
  batch=read(f)
  if not batch:continue
  group=[summary(f.stem,batch[i]) for i in sorted(batch)]
  rows.extend(group)
  v=np.array([x['valid'] for x in group])
  avg=lambda key:np.average([x[key] for x in group],weights=v)
  print(f.stem,'n',sum(x['n'] for x in group),'valid',sum(v),'safe',sum(x['result']=='safe' for x in group),'loss,track,vehicle,road',*[round(avg(k),8) for k in ['total','track','vehicle','road']],'start share',round(sum(x['track']*x['valid']*x['early_frac'] for x in group)/(avg('track')*sum(v)),5),'late track',round(sum(x['late_track']*(x['valid']-30) for x in group)/(sum(v)-30*len(v)),5))
  for r in group:
   print(r['seed'],r['result'],r['n'],r['valid'],'yellow' if r['yellow'] else '-','valid' if r['terminal_valid'] else 'drop',*[round(r[k],4) for k in ['track','vehicle','road','h1_v','h1_r','acc_cmd10','acc_actual10','acc_end']])
 with open('rollouts.csv','w') as f:
  w=csv.DictWriter(f,rows[0].keys())
  w.writeheader()
  w.writerows(rows)
 for e in [10,122]:
  for j in [f'{e}_a0.1',f'{e}_a0.2',str(e+1)]:
   if Path('spe'+j+'.jsonl').exists():
    print(e,j,end=' ')
    compare(read(Path(f'spe{e}.jsonl'))[203],read(Path('spe'+j+'.jsonl'))[203])
