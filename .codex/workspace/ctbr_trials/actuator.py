import json,numpy as np
for file in ['../ctbr_review/panel','adaptive','first']:
 r=list(map(json.loads,open(file+'.jsonl')))
 a=np.array([[x['u'][0],(x['info']['velocity']-x['speed'])*10,x['u'][1]] for x in r if x['speed']>1 and not x['term']])
 print(file,len(a))
 for m in [a[:,0]<-1, a[:,0]>4.9, np.abs(a[:,2])>.4]:
  print(m.sum(), a[m].mean(0),np.quantile(a[m,1],[.1,.9]) if m.any() else None)
