from pathlib import Path
import csv
import numpy as np
import re
rows=[]
for f in ['stage0','stage9','stage19','stage29','swap/stagedynamic','swap/stagepolicy']:
 if not Path(f+'.npz').exists(): continue
 a=np.load(f+'.npz')
 for label,idx in [('train',slice(4)),('eval',slice(4,None))]+[(str(seed),slice(i,i+1)) for i,seed in enumerate(a['seeds'])]:
  live=a['valid'][:,idx]
  raw=a['data'][:,idx]; d=raw[live]
  policy=d[:,0]+d[:,1]
  fields=dict(stage=f,panel=label,n=len(d),policy=policy.mean(),dyn=d[:,2].mean(),longitudinal=d[:,3].mean(),lateral=d[:,4].mean(),heading=d[:,5].mean(),speed=d[:,6].mean(),safety=d[:,1].mean(),early_share=(raw[:30,:,:2].sum(-1)[live[:30]]).sum()/policy.sum(),real_lat_rmse=np.mean(d[:,7]**2)**.5,real_yaw_rmse=np.mean(d[:,8]**2)**.5,real_speed_rmse=np.mean((d[:,9]-10)**2)**.5,real_speed_rmse_after30=np.mean((raw[30:,:,9][live[30:]]-10)**2)**.5,mean_reward=a['rewards'][:,idx][live].mean(),sat=np.mean(d[:,10]>4.999),failed=np.sum(a['status'][:,idx][live]!=1))
  rows.append(fields)
  if label in ('eval','train'): print(' '.join(str(round(v,5)) if type(v)!=str else v for v in fields.values()))
with open('panel.csv','w') as fp:
 w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
for idx in [9,19,29]:
 t=[float(x) for x in re.findall(r'Progress \d+, policy: ([.\d]+)',Path('original.log').read_text())]
 print(idx, np.mean(t[idx-9:idx]),np.mean(t[idx:idx+10]))
