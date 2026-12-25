from pathlib import Path
import csv, torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for tag in ['spe203+10','exp']:
 d={}
 for path in sorted((Path('data')/tag).glob('train*')):
    ea=EventAccumulator(str(path),size_guidance={'scalars':0}).Reload()
    for t in ea.Tags()['scalars']:
        key=path.name.replace(t.replace('/','_')+'_','')
        d[key]={e.step:e.value for e in ea.Scalars(t)}
 print(tag,[(k,len(v)) for k,v in d.items()])
 with open(tag+'.csv','w') as f:
    writer=csv.writer(f); writer.writerow(['epoch',*d])
    for i in sorted(set.intersection(*(set(v) for v in d.values()))):writer.writerow([i,*[v[i] for v in d.values()]])
for p in [Path('data/initial.pt'),*sorted(Path('data/ckpt').glob('*.pt'))]:
 c=torch.load(p,weights_only=True,map_location='cpu')
 print(p.name,c['epoch'],c['eval_loss'],c['metrics'])
 if p.name=='initial.pt': print(list(c['state_dict']))
