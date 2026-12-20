from pathlib import Path
import csv
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

def load(group):
 p=Path('../../../log/ct-br-'+group)
 d={}
 for f in sorted(p.glob('exp/*/events*')):
  a=EventAccumulator(str(f)).Reload()
  k=a.Tags()['scalars'][0]
  x=a.Scalars(k)
  assert [i.step for i in x]==list(range(200))
  d[k.split('/')[-1]]=np.array([i.value for i in x])
 assert np.allclose(d['loss'],[float(r.split()[-1]) for r in (p/'train.txt').read_text().splitlines()[1:]])
 return d

m,s=map(load,('mle','spe'))
with open('epochs.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['experiment','epoch',*m])
 for group,d in [('mle',m),('spe',s)]:
  for i in range(200):w.writerow([group,i,*[round(d[k][i],7) for k in m]])
  for i in (0,10,11,71,72,122,123,199):
   print(group,i,*[round(d[k][i],4) for k in m])
  print('counts',np.unique(d['safe_arrive'].round(1),return_counts=True))
  print('overall',[(k,round(v.mean(),4)) for k,v in d.items()])
  for i in (0,60,100,180):
   win=slice(i,i+20)
   print(i,[(k,round(v[win].mean(),4)) for k,v in d.items()])
  print('Pearson length/success with loss',np.corrcoef([d['loss'],d['episode_len'],d['safe_arrive']])[0])
  print('last 100: k 125-131 crash', sum((d['episode_len'][100:]>=125)&(d['episode_len'][100:]<=131)&(d['crash'][100:]==1)))
  print('20-epoch best',max((d['safe_arrive'][i:i+20].mean(),i) for i in range(181)))
  print('loss*mean len first-last',[(d['loss']*d['episode_len'])[i:i+20].mean() for i in (0,180)])
  print('drop w/lower loss',sum((np.diff(d['loss'])<0)&(np.diff(d['safe_arrive'])<0)),sum(np.diff(d['loss'])<0))
  print('same success comparison',[(i,round(d['loss'][i],4),d['safe_arrive'][i].round(2)) for i in np.argsort(d['loss'])[:10]])
fig,ax=plt.subplots(3,1,figsize=(10,7.3),sharex=True,gridspec_kw={'hspace':.49})
fig.subplots_adjust(left=.09,right=.96,top=.91,bottom=.08)
color='#146e74'
for a in ax:
 a.spines[:].set_visible(False)
 a.grid(axis='y',color='#e4ebee')
 a.set_axisbelow(True)
 a.tick_params(length=0,pad=6,colors='#3f5260')
 a.set_xlim(-1,200)
 a.set_xticks([0,20,40,60,80,100,120,140,160,180,199])
for a,key,title in zip(ax[:2],('safe_arrive','loss'),('MLE   /   Safe arrivals across the same 10 seeds','MLE   /   Training loss')):
 y=m[key]
 a.set_title(title,loc='left',weight='bold',fontsize=12,color='#182f40',pad=10)
 a.plot(y,color='#aac4ce',lw=1,alpha=.85,label='Epoch')
 a.plot(np.arange(19,200),np.convolve(y,np.ones(20)/20,'valid'),color=color,lw=2.4,label='Trailing 20 epochs')
 a.scatter([71],[y[71]],color='#c35526',zorder=4)
ax[0].legend(loc='upper right',ncol=2,frameon=False,fontsize=9)
ax[0].set_ylim(-.015,.57)
ax[0].text(75,.49,'Epoch 71   5/10',fontsize=10,color='#b4461e')
ax[0].yaxis.set_major_formatter(PercentFormatter(1))
ax[1].set_ylim(8.9,14)
ax[1].text(75,9.15,'9.278',color='#b4461e')
a=ax[-1]
a.set_title('SPE   /   Route completion on seed 203',loc='left',weight='bold',fontsize=12,color='#182f40',pad=10)
for key,label,c in [('crash','Vehicle crash','#b54f2c'),('out','Off road','#72568b'),('safe_arrive','Safe arrival',color)]:
 x=np.where(s[key]>.5)[0]
 a.scatter(x,s['completion'][x],label=label,s=52 if key=='safe_arrive' else 14,color=c,edgecolors='none')
a.set_ylim(.23,1.13)
for i in (10,122):a.text(i+3,.97,str(i),color=color)
a.yaxis.set_major_formatter(PercentFormatter(1))
a.legend(loc='lower right',ncol=3,frameon=False,fontsize=9)
a.set_xlabel('Epoch',color='#3f5260')
plt.savefig('curves.png',dpi=165)
