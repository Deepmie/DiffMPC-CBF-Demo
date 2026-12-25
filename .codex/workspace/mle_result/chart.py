import csv,json
from pathlib import Path
data=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(open('spe203+10.csv'))]
for r in data:
    assert r['rd_mean']==r['veh_mean']
    del r['rd_mean'],r['veh_mean']
    assert abs(r['policy']-r['track']-.5*(r['veh']+r['road']))<1e-5
    r['safety']=.5*(r['veh']+r['road'])
with open('metrics.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
html="""<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>十场景训练 · 到达率与训练目标</title>
<style>body{font:16px/1.6 system-ui,sans-serif;background:#f4f6f7;color:#122a3b;margin:0 auto;max-width:1040px;padding:22px}h1{font-size:clamp(22px,3.5vw,33px);margin:.3em 0}small{color:#556579}section{background:white;padding:14px 18px;margin:12px 0;border-radius:10px}svg{display:block;width:100%;overflow:visible}header{font-weight:700}span,button{display:inline-block;margin-right:1rem}input{accent-color:#116d67;width:97%}button{color:#1b4050;background:#eef3f6;border:1px solid #ced8dd;padding:5px 9px;border-radius:5px;cursor:pointer}#readout{font-variant-numeric:tabular-nums}#control{position:sticky;top:0;z-index:2;box-shadow:0 2px 6px #10242a15}text{font-size:14px;fill:#566e7d}p{margin:4px 0}</style>
<small>CT-BR-MLE　/　203–212　/　每轮固定十场景　/　更新前表现</small>
<h1>跟踪损失下降，出界次数上升</h1>
<p>第 0–9 轮平均到达率为 73%，第 69–78 轮为 52%。最低总损失出现在第 68 轮，当轮有 5 辆车安全到达、5 辆车出界。</p>
<section id="control"><button onclick="show(0)">初始权重</button><button onclick="show(68)">最低损失</button><button onclick="show(78)">第 78 轮</button><b id="step"></b><br><input id="slider" aria-label="选择轮次" type="range" min="0" max="78" oninput="show(+this.value)"><div id="readout"></div></section>
<div id="plots"></div>
<small>浅线为逐轮观测，深线为最近 10 轮的均值，前 9 轮使用当时已有数据。每个场景的车辆和道路风险按收敛步聚合。图中道路项读取 train/loss 的 road，原日志里的 rd_mean 重复记录了 veh_mean，已排除。训练集上的变化无法推断陌生场景的表现。</small>
<script>
const a=DATA,plots=document.querySelector('#plots'),X=i=>55+880*i/(a.length-1),colors=['#08776e','#cc5227','#5957a7'];
for(const [title,hi,names] of [['闭环表现',1,{safe_arrive:'安全到达',out:'出界',crash:'撞车'}],['损失构成',2.5,{policy:'总损失',track:'跟踪项',safety:'两项风险加权和'}],['风险项（乘权重前）',.25,{road:'道路',veh:'车辆'}],['求解与路程',1,{sqp_sr:'SQP 收敛率',completion:'完成度'}]]){
let Y=v=>157-145*v/hi,box=document.createElement('section'),chart='',legend='';
for(let j=0;j<5;j++){let y=Y(j*hi/4);chart+='<path stroke="#e0e8ed" d="M55 '+y+'H935"/><text x="2" y="'+(y+5)+'">'+(hi===1?j*25+'%':+(j*hi/4).toFixed(3))+'</text>'}
for(let i of [0,10,20,30,40,50,60,70,78])chart+='<text text-anchor="middle" x="'+X(i)+'" y="178">'+i+'</text>';
Object.keys(names).forEach((k,j)=>{legend+='<span style="color:'+colors[j]+'">● '+names[k]+'</span>';for(const n of [1,10]){let points=a.map((r,i)=>{let b=a.slice(Math.max(0,i-n+1),i+1);return X(i)+','+Y(b.reduce((s,e)=>s+e[k],0)/b.length)}).join(' ');chart+='<polyline points="'+points+'" fill="none" stroke="'+colors[j]+'" stroke-width="'+(n===1?1.5:2.6)+'" stroke-opacity="'+(n===1?.34:1)+'"/>'}});
box.innerHTML='<header>'+title+'</header>'+legend+'<svg viewBox="0 0 950 184">'+chart+'<line y1="8" y2="157" stroke="#283a4a" stroke-dasharray="4 4"/></svg>';
let svg=box.querySelector('svg');svg.onpointermove=e=>{if(e.pointerType==='mouse')pick(e)};svg.onclick=pick;function pick(e){let b=svg.getBoundingClientRect();show(Math.round(((e.clientX-b.left)*950/b.width-55)/880*78))}plots.append(box)}
function show(i){i=Math.max(0,Math.min(78,i));let r=a[i];document.querySelector('#slider').value=i;document.querySelector('#step').textContent='第 '+i+' 轮';document.querySelector('#readout').textContent='到达 '+Math.round(r.safe_arrive*10)+'/10　出界 '+Math.round(r.out*10)+'/10　撞车 '+Math.round(r.crash*10)+'/10　总损失 '+r.policy.toFixed(3)+'　跟踪 '+r.track.toFixed(3)+'　道路 '+r.road.toFixed(3)+'　车辆 '+r.veh.toFixed(3)+'　SQP '+(100*r.sqp_sr).toFixed(1)+'%';document.querySelectorAll('line').forEach(l=>{l.setAttribute('x1',X(i));l.setAttribute('x2',X(i))})}
show(68)
</script></html>"""
assert len(data)==79
html=html.replace('DATA',json.dumps(data))
Path('curves.html').write_text(html)
Path('check.js').write_text(html.split('<script>')[1].split('</script>')[0])
