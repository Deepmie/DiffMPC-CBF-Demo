import json,numpy as np,sys
from metrics import read,details,save
for f in sys.argv[1:]:
 rows=read(f)
 a=[details(t) for t in rows]
 save('data/'+f+'.csv',a)
 for k in [115,118,120,124,126,128,129,130,133,180,184,187,189,191,192,193,194,196,199]:
  if k>=len(rows):break
  print(f,k,*(round(float(a[k][y]),4) for y in 'v a steer gap h hmin p1 p2 s1 s2 sv sr lam1 dualroad'.split()))
