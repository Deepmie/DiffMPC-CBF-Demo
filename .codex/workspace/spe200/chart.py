import numpy as np,csv
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
f=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
r=list(csv.DictReader(open('eval.csv')))
def col(k):return np.array([float(t[k]) for t in r])
x=col('update');l=col('loss');n=col('length');t=np.load('series.npz')['train_loss_policy']
ink,blue,red,green,gold='#19354b','#216493','#bf4741','#008063','#b66d07'
plt.rcParams.update({'font.size':10,'text.color':ink,'ytick.color':ink,'xtick.color':ink,'axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,'axes.spines.left':False})
fig,aa=plt.subplots(3,1,figsize=(10.6,8.3),sharex=True,gridspec_kw={'height_ratios':[1.35,1,1]})
fig.subplots_adjust(left=.092,right=.956,top=.86,bottom=.125,hspace=.52)
def text(x,y,s,size=11,c=ink):fig.text(x,y,s,fontproperties=f,fontsize=size,color=c)
text(.06,.941,'场景 203    |    第 100 次更新后到达终点，随后 10 次评估均碰撞',17)
text(.06,.9,'ct-br-spe      /      同一场景，200 次参数更新      /      训练损失按产生轨迹时已完成的更新次数对齐',10)
for a,title in zip(aa,['训练与评估 loss','每次评估执行的控制步数','评估 loss × 执行步数（保留预测时域内的平均）']):
 a.set_title(title,loc='left',fontproperties=f,pad=8)
 a.grid(axis='y',color='#e5ebee')
 a.axvline(100,c=green,ls=':',lw=1.3)
 a.set_xlim(-1,203);a.set_xticks(np.arange(0,201,10));a.tick_params(length=0,pad=5)
for label,c,k in [('碰撞',red,'crash'),('出界',gold,'out'),('安全到达',green,'success')]:
 m=col(k)>0
 for a,v in zip(aa,[l,n,l*n]):
  a.scatter(x[m],v[m],c=c,s=42 if k=='success' else 30,zorder=4,label=label)
aa[0].plot(t,c=blue,lw=1.25,alpha=.75,label='训练')
aa[0].set_ylim(5.7,12.6)
aa[0].legend(ncol=4,frameon=False,prop=f,loc='lower right',bbox_to_anchor=(1,1.0))
for a,v in zip(aa[1:],[n,n*l]):
 a.plot(x,v,c='#a2b5bf',lw=1.5,zorder=1)
aa[1].set_ylim(100,250);aa[1].set_yticks([120,160,200,240])
aa[1].text(104,225,'233',color=green)
aa[2].set_ylim(1260,1530);aa[2].set_yticks([1300,1400,1500])
aa[2].text(104,1485,'1497.8',color=green)
text(.46,.058,'已完成的参数更新次数',10)
text(.09,.016,'彩色圆点表示 20 次评估结果。末图用于检查平均损失对回合长度的敏感性。',10)
fig.savefig('training.png',dpi=180)
fig.savefig('preview.png',dpi=88)
