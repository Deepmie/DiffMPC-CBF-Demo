from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import numpy as np,csv
p=Path('../../../log/ct-br-spe')
d={}
for f in sorted(p.glob('spe203/*/events*')):
 a=EventAccumulator(str(f)).Reload()
 k=a.Tags()['scalars'][0]
 x=a.Scalars(k)
 assert [r.step for r in x]==list(range(200))
 d[f.parent.name[6:]]=np.array([i.value for i in x])
assert np.allclose(d['loss_policy'],[float(r.split('policy: ')[-1].split(',')[0]) for r in (p/'train.txt').read_text().splitlines()[1:]],atol=1e-6)
X=np.array(list(d.values())).T
with open('epochs.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['epoch',*d])
 for i,row in enumerate(X):w.writerow([i,*row])
print(list(d))
print('last out',np.where(d['out_out'])[0][-1])
for mask in [d['out_out']>0,d['crash_crash']>0,np.arange(200)>=0,np.arange(200)>=120]:
 print(mask.sum(),X[mask].mean(0).round(5),np.unique(d['episode_len_episode_len'][mask],return_counts=True), 'range',d['loss_policy'][mask].min(),d['loss_policy'][mask].max(), 'completion',d['completion_completion'][mask].max())
