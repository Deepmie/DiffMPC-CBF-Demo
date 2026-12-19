import numpy as np,csv
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
data=list(csv.DictReader(open('target.csv')))[-15:]
def v(key):return np.array([float(d[key] or 'nan') for d in data])
k=v('k')
blue,red,teal,ink='#1a5b89','#b93c2c','#087766','#18334c'
plt.rcParams.update({'font.size':10,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,ax=plt.subplots(3,1,figsize=(10.2,8.6),sharex=True)
fig.subplots_adjust(left=.10,right=.96,top=.855,bottom=.11,hspace=.56)
fig.text(.06,.944,'场景 203  |  第 123 步重新规划后，前车的一阶条件首次转负',fontproperties=font,fontsize=18)
fig.text(.06,.899,'ct-br-spe    /    预测时域 1.5 秒    /    按碰撞车辆 ID 对齐    /    视频从第 0 步开始编号',fontproperties=font,fontsize=11,color=blue)
def line(i,x,y,name,c,style='-'):
 ax[i].plot(x,y,style,color=c,label=name,lw=2,marker='o',ms=4)
line(0,k+1,v('next_pred'),'上一轮对本步的预测',blue,'--')
line(0,k,v('psi1'),'本步重新规划',red)
line(1,k,v('psi2'),'计划首行',blue)
line(1,k,v('min_psi2'),'整个计划的最小值',teal,'--')
line(1,k,v('psi2_executed'),'相邻帧事后重算',red)
line(2,k,v('v'),'自车',blue)
line(2,k,v('other_v'),'前车',teal)
for i,a in enumerate(ax):
 a.grid(axis='y',color='#dfe8ef',lw=.7)
 a.axhline(0,lw=1,color='#7f94a0',zorder=0)
 a.axvline(123,lw=1,color='#778c9f',ls=':')
 a.set_title(['一阶条件 $ψ_1$','二阶条件 $ψ_2$（未加松弛）','速度（m/s）'][i],fontproperties=font,fontsize=12,loc='left',pad=12)
 a.legend(ncol=3,prop=font,frameon=False,loc='lower right',bbox_to_anchor=(1,1.008),borderaxespad=0)
 a.set_xticks(k);a.set_xlim(113.8,128.2);a.tick_params(length=0,labelbottom=True,pad=5)
ax[0].annotate('+0.0992',(123,.09916),(123.45,.23),color=blue,arrowprops={'arrowstyle':'-','color':blue})
ax[0].annotate('−0.0232',(123,-.02323),(121.1,-.108),color=red,arrowprops={'arrowstyle':'-','color':red})
fig.text(.10,.034,'事后重算使用连续三帧的起点 h 与对应 γ，需要两帧后续观测，因此止于第 126 步。第 128 步执行后碰撞。',fontproperties=font,fontsize=10)
fig.savefig('recursion.png',dpi=180)
fig.savefig('preview.png',dpi=84)
