import numpy as np,matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
f=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
a=np.genfromtxt('epochs.csv',delimiter=',',names=True)
x=a['epoch'];n=a['steps'];loss=a['loss'];total=a['loss_x_valid']
ink,blue,red,green,gold='#182e43','#226197','#bf4741','#008061','#b26b08'
plt.rcParams.update({'font.size':10,'text.color':ink,'ytick.color':ink,'xtick.color':ink,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,'axes.spines.left':False})
fig,ax=plt.subplots(3,1,figsize=(11.8,8.6),sharex=True,gridspec_kw={'height_ratios':[1,1,.78]})
fig.subplots_adjust(left=.091,right=.966,top=.86,bottom=.112,hspace=.52)
def text(x,y,s,size=11,c=ink):fig.text(x,y,s,fontproperties=f,fontsize=size,color=c)
text(.064,.944,'场景 203    |    两次到达后，下一轮都在完成一半路线前碰撞',18)
text(.064,.903,'ct-br-spe     /     200 个训练回合     /     每轮重置为同一场景，按更新前的策略记录',11)
for j,title in enumerate(['训练 loss','路线完成度（%）','训练 loss × 收敛步数']):
 b=ax[j];b.set_title(title,loc='left',fontproperties=f,pad=9)
 b.grid(axis='y',color='#e5ebee');b.set_xlim(-1,201);b.set_xticks(np.arange(0,201,10));b.tick_params(length=0,pad=5)
 for i in [11,100]:b.axvline(i,color=green,ls=':',lw=1.1)
 for i in (50,100,150):b.axvline(i,color=ink,alpha=.1,lw=1)
 y=[loss,100*a['completion'],total][j]
 b.plot(x,y,c='#99aabd',lw=.82)
 for field,c,label,size in [('collision',red,'车辆碰撞 187',11),('out',gold,'出界 11',23),('safe_arrive',green,'安全到达 2',55)]:
  m=a[field]>0;b.scatter(x[m],y[m],s=size,color=c,zorder=3,label=label)
ax[0].legend(loc='lower right',bbox_to_anchor=(1,1.0),prop=f,ncol=3,frameon=False)
ax[1].set_ylim(42,105);ax[1].set_yticks([50,60,70,80,90,100])
for i in [11,100]:ax[1].text(i+3,95,'epoch '+str(i),color=green)
ax[2].set_ylim(1270,1590);ax[2].set_yticks([1300,1400,1500])
text(.485,.054,'Epoch',10)
text(.092,.017,'末图消去有效控制步数的分母，保留每次 MPC 内的预测时域平均，仅用于诊断。',10)
fig.savefig('epochs.png',dpi=170)
fig.savefig('small.png',dpi=84)
