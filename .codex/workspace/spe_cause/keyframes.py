from metrics import read
import numpy as np
import sys
def summarize(f):
 a=read(f)
 print(f,len(a),[(r['k'],r['status']) for r in a if r['status']!=1])
 for lo,hi in [(65,80),(100,114),(114,133),(154,171),(179,204),(218,234)]:
  b=a[lo:hi]
  if not b:continue
  minP=lambda k,j: min(min(row[k][0][j]) for row in b)
  print(lo,'k_max',max(b,key=lambda r:r['iters'])['k'],'iter',max(r['iters'] for r in b),'a_min',round(min(r['plan'][0][4] for r in b),3),'psi',np.round([minP(k,j) for j in [slice(0,3),slice(3,5)] for k in ['p1','p2']],4))
for f in sys.argv[1:]:summarize(f)
