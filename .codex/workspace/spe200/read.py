from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
import pathlib, numpy as np,csv
base=pathlib.Path('../../../log/ct-br-spe')
def series(f):
 pairs=[(e.step,v.simple_value) for e in LegacyEventFileLoader(str(f)).Load() for v in e.summary.value]
 assert [p[0] for p in pairs]==list(range(len(pairs)))
 return np.array([p[1] for p in pairs])
D={f.parent.name:series(f) for f in (base/'exp').glob('*/*events*')}
tr=D['train_loss_policy']
print(len(D),len(tr),np.argmin(tr),min(tr))
for i in range(0,200,20):
 x=tr[i:i+20];print(i,np.round([min(x),np.median(x),max(x),x.std(),sum(x<9)],4))
rows=[]
for i,l in enumerate(D['eval_loss_policy']):
 f=lambda key:D['eval_metrics_'+key][i]
 row=dict(step=i,update=10*(i+1),loss=l,success=int(f('safe_arrive')),crash=int(f('crash')),out=int(f('out')),completion=f('completion'))
 for tag in ['psi0','psi1','gamma0','gamma1']:
  a=np.array([D[f'eval_hocbf_eval{i}-{tag}_{s}'] for s in ['vec0','vec1','vec2','left','right']])
  row['length']=a.shape[1]
  if tag.startswith('psi'):
   for name,seg in [('veh',a[:3]),('road',a[3:])]:
    row[tag+name]=seg.min()
    row[tag+name+'count']=int((seg.min(axis=0)<-1e-4).sum())
    row[tag+name+'at']=seg.min(axis=0).argmin()
  else:row[tag+'near']=a[0,120] if a.shape[1]>120 else None
 row['sum_equiv']=l*row['length'];row['next_train']=tr[i*10+10] if i<19 else None
 rows.append(row)
print(*rows[0].keys())
for row in rows:print(*[str(round(float(x),4)) if x!=None else '-' for x in row.values()])
with open('eval.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
np.savez('series.npz',**D)
