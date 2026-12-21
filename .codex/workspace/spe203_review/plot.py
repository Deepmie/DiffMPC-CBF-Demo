from results import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

rust='#ba4d29'
teal='#047467'
purple='#6b58a4'
ink='#172e43'
fig,(a,b,c)=plt.subplots(3,1,figsize=(10.5,8.3),gridspec_kw={'height_ratios':[1,1,1]})
fig.subplots_adjust(left=.09,right=.95,top=.93,bottom=.09,hspace=.68)
for ax,title in zip([a,b,c],['No arrivals in 200 epochs   /   Training loss by outcome','Truck speed   /   One step changes the traffic pattern','Epoch 199   /   Predicted truck barrier before impact']):
    ax.spines[:].set_visible(False)
    ax.set_title(title,fontsize=13,weight='bold',loc='left',color=ink,pad=12)
    ax.grid(axis='y',color='#e4eaee')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6,colors='#526572')
d=np.genfromtxt('epochs.csv',delimiter=',',names=True)
for field,color,label in [('crash_crash',rust,'Crash'),('out_out',purple,'Off road')]:
    sel=d[field]>0
    a.scatter(d['epoch'][sel],d['loss_policy'][sel],color=color,label=label,s=14,edgecolors='none')
a.axvspan(112,199,alpha=.075,color=rust)
a.text(126,.72,'88 consecutive crashes',color=rust,fontsize=11)
a.legend(loc='lower right',frameon=False,ncol=2)
a.set(xlim=(-1,200),ylim=(.48,.97),xlabel='Epoch',ylabel='Loss')
for file,col,label in [('idm_late_20.csv',teal,'Traffic starts at k = 20'),('idm_late_21.csv',rust,'Traffic starts at k = 21')]:
    z=np.genfromtxt(file,delimiter=',',names=True)
    b.plot(z['k'],z['truck_speed'],lw=2.3,label=label,color=col)
    v=z['truck_speed'][z['k']==100][0]
    b.scatter(100,v,color=col,s=32)
    b.text(101,v+.25,f'{v:.2f} m/s',color=col)
b.set(xlim=(75,117),ylim=(0,10),xlabel='Control step k   (0.1 s per step)',ylabel='Speed (m/s)')
b.legend(loc='lower left',frameon=False)
d=np.genfromtxt('late.csv',delimiter=',',names=True)
c.axhspan(-1.1,0,color=rust,alpha=.07)
c.axhline(0,color=rust,ls='--',lw=1)
c.axhline(.5,color=teal,ls='--',lw=1)
c.plot(d['k'],d['min_h'],color=ink,lw=2.2,marker='o',ms=4)
c.text(106,.65,'Loss threshold   h = 0.5',color=teal)
c.text(106,.09,'Barrier boundary   h = 0',color=rust)
c.axvspan(107,117.1,color=purple,alpha=.09)
c.text(108,1.65,'Top 11 risk steps',color=purple)
c.scatter(117,d['min_h'][-1],color=rust,s=50,zorder=3)
c.set(xlim=(98.8,117.5),ylim=(-1.12,2.17),xticks=[99,102,104,107,110,113,115,117],xlabel='Control step k   (impact after k = 117)',ylabel='Minimum planned h')
fig.savefig('diagnosis.png',dpi=145)
