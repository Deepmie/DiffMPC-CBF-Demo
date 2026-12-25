from summarize import *
for e in (10,122):
 first=read(Path(f'spe{e}.jsonl'))[203]
 for name in [f'{e}_a0.1',f'{e}_a0.2',str(e+1)]:
  second=read(Path(f'spe{name}.jsonl'))[203]
  n=min(len(first),len(second))
  valid=np.array([x['valid'] and y['valid'] for x,y in zip(first,second)])
  print(e,name,'n=',n,'common valid',valid.sum())
  for rows in (first[:n],second[:n]):
   loss=np.array([r['loss'] for r in rows])[valid]
   print('average',loss.mean(0),'total',loss.sum(1).mean(),'first 30 sum',loss[:30].sum(0))
  compare(first,second)
