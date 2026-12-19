import json,numpy as np
from collections import Counter
def result(f):
 raw=[json.loads(l) for l in open(f+'.jsonl') if l.endswith('}\n')]
 for end in (80,200,320):
  scores=[]
  for seed in range(201,206):
   rows=[r for r in raw if r['seed']==seed and r['t']<=end]
   if not rows:continue
   last=rows[-1]; info=last['info']
   loss=np.array([r['pred']+r['safe'] for r in rows])
   scores.extend(loss)
   print(end,seed,len(rows),round(loss.mean(),5),round(np.mean([r['safe'] for r in rows]),6),Counter(r['status'] for r in rows),round(info['route_completion'],3),[k for k,v in info.items() if v==1],sum(r['h']<0 for r in rows))
  print('overall',np.mean(scores))
if __name__=='__main__':result('panel')
