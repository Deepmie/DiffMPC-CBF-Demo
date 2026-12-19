from stats import *
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import csv
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
d=load('trace')
q=list(map(json.loads,open('trace_truth.jsonl')))
target=q[-1]['others'][0][-1]
rows=[]
for t in range(110,129):
 i=t-1
 j=next(j for j,y in enumerate(q[i]['others']) if y[-1]==target)
 h=d['h'][i,:,j]; raw=d['cbf'][i,:,j];s=d['slack'][i,:,j]
 a=q[i]['others'][j]
 rows.append(dict(step=t,ego_speed=d['state'][i,3],other_speed=a[3],acc=d['u'][i,0],steer=d['u'][i,1],status=d['status'][i],slot=j,range_m=np.linalg.norm(d['state'][i,:2]-a[:2]),h0=h[0],h1=h[1],h_min=h.min(),psi1=h[1]-(1-d['gamma'][i,0,j,0])*h[0],psi2=raw.min(),slack=s.max(),relaxed_min=(raw+s).min(),estimated_yaw=d['oyaw'][i,0,j,0],observed_yaw=a[2],crash=d['info'][i]['crash_vehicle']))
with open('approach.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
v={k:np.array([r[k] for r in rows]) for k in rows[0]}
plt.rcParams.update({'font.size':11,'text.color':'#183448','ytick.color':'#496177','xtick.color':'#496177','axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.right':False,'axes.spines.left':False})
fig,ax=plt.subplots(3,1,figsize=(10,7.2),sharex=True)
fig.subplots_adjust(left=.1,right=.94,top=.807,bottom=.11,hspace=.63)
def txt(x,y,s,size,color='#183448'):fig.text(x,y,s,fontproperties=font,fontsize=size,color=color)
txt(.065,.925,'场景 203   |   碰撞前的 1.8 秒，规划器仍判断有余量',20)
txt(.067,.879,'同一辆前车，按车辆 ID 跟踪。第 128 步执行控制后，MetaDrive 报告车辆碰撞。',11,'#496177')
for a in ax:
 a.grid(axis='y',color='#dce5ed',linewidth=.7)
 a.tick_params(length=0,pad=6)
 a.axvline(128,color='#ce442f',ls='--')
 a.set_xlim(110,128.35)
 a.axhline(0,color='#91a7b4',lw=.9)
for a,title in zip(ax,['实际车速（m/s）','预测时域内的最小车辆 h（正值表示模型判定安全）','二阶 CBF 约束的最大松弛量']):
 a.set_title(title,loc='left',fontproperties=font,fontsize=12,pad=8)
for a,key,c in [(ax[0],'ego_speed','#14638a'),(ax[0],'other_speed','#cf601b'),(ax[1],'h_min','#197f77')]:
 a.plot(v['step'],v[key],color=c,lw=2.3,marker='o',ms=4)
ax[0].text(124,6.5,'自车',fontproperties=font,color='#14638a')
ax[0].text(124,1.6,'前车',fontproperties=font,color='#cf601b')
ax[0].set_ylim(-.6,11)
ax[1].set_yscale('symlog',linthresh=1);ax[1].set_ylim(-.12,9)
ax[1].set_yticks([0,.5,1,3,7],['0','0.5','1','3','7'])
ax[1].text(126,1,'h = 0.327',color='#197f77')
ax[2].bar(v['step'],v['slack'],color='#dc7a3d',width=.66)
ax[2].set_xticks(range(110,129,2));ax[2].set_ylim(-.002,.052)
ax[2].text(122.3,.021,'最后一步松弛量接近零',fontproperties=font)
txt(.10,.021,'横轴为环境步数（从 1 开始），每步 0.1 秒。预测时域 15 步。',10,'#496177')
fig.savefig('approach.png',dpi=160)
