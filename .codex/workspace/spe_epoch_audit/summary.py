from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
from pathlib import Path
import numpy as np,csv
base=Path('../../../log/ct-br-spe')
def series(f):
 pairs=[(e.step,v.simple_value) for e in LegacyEventFileLoader(str(f)).Load() for v in e.summary.value]
 assert [p[0] for p in pairs]==list(range(200))
 return np.array([p[1] for p in pairs])
D={f.parent.name[6:].rsplit('_',1)[0] if 'sqp_sr' not in f.parent.name and 'safe_arrive' not in f.parent.name and 'episode_len' not in f.parent.name else f.parent.name.split('_',1)[1].rsplit('_',2)[0]:series(f) for f in (base/'exp').glob('*/*events*')}
print(D.keys())
l,n,c,o,s,p,q=[D[k] for k in 'loss episode_len crash out safe_arrive completion sqp_sr'.split()]
x=np.arange(200)
nt=np.rint(n*q).astype(int)
assert abs(n*q-nt).max()<1e-4
a=np.load('../spe200/series.npz')['train_loss_policy']
print('old',np.sum(l==a),abs(l-a).max(),'log',abs(l-np.array([float(line.split()[-1]) for line in open(base/'train.txt') if 'Train ' in line])).max())
print('totals',n.sum(),nt.sum(),(n-nt).max(),q.min(),(n==nt).sum(),np.unique(s+c+o,return_counts=True))
print('lengths',np.unique(n,return_counts=True))
print('out',x[o>0],'success',x[s>0])
for name,w in [('all',x>=0),('early',p<.6),('late',p>=.6),('short',n<150),('long',n>=150),('sqp100',n==nt)]+[(i,(x>=i)&(x<i+50)) for i in range(0,200,50)]:
 print(name,len(x[w]),'c o s',sum(c[w]),sum(o[w]),sum(s[w]),'late',(p[w]>=.6).sum(),'completion',p[w].mean().round(4),'loss',l[w].mean().round(3),'fails',sum(n[w]-nt[w]),'allgood',(nt[w]==n[w]).sum(),'loss_range',l[w].min().round(3),l[w].max().round(3))
for z in (1/n,1/nt,p,q):print('corr',np.corrcoef(l,z)[0,1])
for z in [l,l*nt,l*n]:print('cv',z.std()/z.mean(),np.quantile(z,[0,.25,.5,.75,1]))
for i in x[(n>=150)|(x>=97)&(x<=103)|(q<.965)]:
 print(i,int(n[i]),round(l[i],3),round(p[i],4),int(c[i]),int(o[i]),int(s[i]),int(n[i]-nt[i]),round(l[i]*nt[i],2))
print('all_good_crash',sum(c[n==nt]))
with open('epochs.csv','w') as f:
 w=csv.writer(f);w.writerow(['epoch','steps','valid','sqp_fail','loss','loss_x_valid','collision','out','safe_arrive','completion','sqp_sr'])
 w.writerows(zip(x,n.astype(int),nt,(n-nt).astype(int),l,l*nt,c.astype(int),o.astype(int),s.astype(int),p,q))
