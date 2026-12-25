import numpy as np
from pathlib import Path
d=np.load('inputs.npz')
tags=[t for t in ('initial','best','vh','rd','cost') if Path('probe_'+t+'.npz').is_file()]
s=[np.load('probe_'+t+'.npz') for t in tags]
ids=s[0]['ids']
assert all(np.array_equal(v['ids'],ids) for v in s)
print(tags,'counts',[v['valid'].sum().item() for v in s])
joint=np.stack([v['valid'] for v in s]).all(0)
for subset in [joint,(s[0]['valid']&s[1]['valid'])]:
 print('common n',subset.sum(),'with nonnegative h0',np.sum(subset&(d['b'][ids,0,3:].min(1)>=0)))
 for tag,x in zip(tags,s):
    if not x['valid'][subset].all(): continue
    m=x['m'][subset]
    print(tag,'track, road h, road risk, vehicle risk, abs steer, accel',np.array([m[:,0].mean(),m[:,1].mean(),m[:,3].mean(),m[:,4].mean(),np.abs(m[:,6]).mean(),m[:,5].mean()]).round(5),'hRd < .2, <0', (m[:,1]<.2).sum(),(m[:,1]<0).sum())
 print('by seed', 'n,track drop, mean margin change, mean rd risk change')
 diff=s[1]['m']-s[0]['m']
 for seed in range(203,211):
    a=diff[subset&(d['seed'][ids]==seed)]
    print(seed,len(a),np.array([-a[:,0].mean(),a[:,1].mean(),a[:,3].mean()]).round(5))
 if (s[0]['valid']&s[1]['valid']==joint).all():break
print('common sample risk concentration')
for tag,x in zip(tags,s):
 m=x['m'][joint]
 print(tag,'risk top 1 share',m[:,3].max()/m[:,3].sum(),'risk top 3',np.sort(m[:,3])[-3:].sum()/m[:,3].sum())
