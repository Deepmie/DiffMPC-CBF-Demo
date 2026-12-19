import csv,sys
import numpy as np
def read(f):
 return np.genfromtxt('data/'+f+'.csv',delimiter=',',names=True)
for name in sys.argv[1:]:
 a=read(name)
 print(name,len(a))
 for i,j in [(0,30),(50,80),(90,114),(114,138),(138,181),(181,200),(200,240)]:
  b=a[i:j]
  if len(b)==0:continue
  print(i,j,'gap/time',round(min(b['gap']),4),int(b['k'][b['gap'].argmin()]),'acc',np.round([min(b['a']),max(b['a'])],2),'v',np.round([min(b['v']),max(b['v'])],2),'min1,2',np.round([min(b['p1_min']),min(b['p2_min'])],3),'slack',np.round([max(b['sv']),max(b['sr'])],3),'iters',int(max(b['iterations'])),'fails',sum(b['status']!=1))
