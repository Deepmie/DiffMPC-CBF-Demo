import json
from pathlib import Path
data={}
for tag in ['initial','joint','split','masked','guarded']:
    data[tag]=[json.loads(l) for l in open('branch_'+tag+'.jsonl')]
html="""<!doctype html><html lang=zh-CN><meta charset=UTF-8><meta name=viewport content="width=device-width,initial-scale=1"><title>道路风险与闭环执行</title>
<style>body{background:#f3f5f8;color:#193044;font:16px/1.6 system-ui,sans-serif;max-width:940px;margin:auto;padding:22px}h1{font-size:1.65em;margin:.4em 0}p{margin:6px 0}section{border-radius:14px;background:white;padding:18px;margin:20px 0}select{font:inherit;border:1px solid #a2b1c4;padding:4px 10px;border-radius:6px;margin:0 12px 8px 0}small{color:#4d6075}svg{width:100%;display:block}text{font:14px system-ui;fill:#46576c}table{border-collapse:collapse;width:100%;text-align:center;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:4px;border-bottom:1px solid #ecf0f6}tr.bad{background:#fff1ed}tr.warn{background:#fff9d7}span{white-space:nowrap;margin-right:18px;font-weight:600}</style>
<small>MetaDrive　/　10 个相同起点　/　每段至多 12 步</small>
<h1>道路风险何时能传回 Barrier 网络？</h1>
<p>看 206 号场景的前 5 步。预测余量始终高于 0.2 m，执行后的余量已经跌破零。之后 SQP 未收敛，预测风险无法参与梯度更新。可以切换到 207、208 比较。</p>
<section><label>场景 <select id="seed"></select></label><label>方案 <select id="mode"></select></label><p id="summary"></p>
<span style="color:#2549a0">● 未来最低预测余量</span><span style="color:#008270">● 执行一步后余量</span><span style="color:#ab4935">▥ 未收敛</span>
<svg viewBox="0 0 900 295" id="chart"></svg><small>单位为米。虚线位于 0.2 m，为道路损失开始生效的阈值。零点包含控制器预留的车身安全边距。负值不一定触发环境出界。</small></section>
<section><b>逐步检查</b><table><thead><tr><th>控制步</th><th>SQP</th><th>预测最低</th><th>一步执行</th><th>道路惩罚</th><th>出界</th></tr></thead><tbody id="records"></tbody></table><small>道路惩罚列显示该步能否提供非零的道路风险项。执行余量使用仿真后自车状态和规划时第 1 个未来节点的道路几何计算。两条线分别对应预测期最小值和下一步实测值，差值不能直接解释为一步预测误差。</small></section>
<script>
const data=RECORDS,by=id=>document.getElementById(id),s=by('seed'),m=by('mode');
for(let i=201;i<=210;i++)s.add(new Option(i,i));s.value=206;
for(const [k,v] of Object.entries({initial:'初始权重',joint:'联合训练',split:'严格分工',masked:'仅截断跟踪',guarded:'分工加截断'}))m.add(new Option(v,k));m.value='split';
function draw(){let arr=data[m.value].filter(r=>r.seed==+s.value),ok=r=>r.st==='CONVERGED',active=r=>ok(r)&&r.hroad<.2;
by('summary').textContent=arr.length+' 步中有 '+arr.filter(ok).length+' 步收敛，'+arr.filter(active).length+' 步提供非零道路风险。'+(arr.some(r=>r.out)?'片段内出界。':'片段内未出界。');
let vs=arr.flatMap(r=>[r.actual_rd,r.hroad]),low=Math.min(-.2,Math.floor(Math.min(...vs)*5)/5),high=Math.max(.4,Math.ceil(Math.max(...vs)*5)/5);
let dx=818/arr.length,X=i=>65+(i+.5)*dx,Y=v=>254-230*(v-low)/(high-low),svg='',rows='';
arr.forEach((r,i)=>{if(!ok(r))svg+='<rect fill="#fce9e4" x="'+(X(i)-dx/2)+'" y="24" width="'+dx+'" height="230"/>';svg+='<text x="'+X(i)+'" y="277" text-anchor="middle">'+(r.start+r.j)+'</text>';rows+='<tr class="'+(!ok(r)?'bad':active(r)?'warn':'')+'"><td>'+(r.start+r.j)+'</td><td>'+(ok(r)?'收敛':'未收敛')+'</td><td>'+r.hroad.toFixed(3)+'</td><td>'+r.actual_rd.toFixed(3)+'</td><td>'+(!ok(r)?'排除':active(r)?'有':'零')+'</td><td>'+(r.out?'是':'—')+'</td></tr>'});
for(const y of [...new Set([low,0,.2,high])]){svg+='<path d="M65 '+Y(y)+' H883" stroke="'+(y===0?'#485776':'#b9c3cd')+'" '+(y===.2?'stroke-dasharray="5 5"':'')+'/><text x="7" y="'+(Y(y)+5)+'">'+y.toFixed(1)+'</text>'}
for(const [k,c] of [['hroad','#2549a0'],['actual_rd','#008270']]){svg+='<polyline points="'+arr.map((r,i)=>X(i)+','+Y(r[k])).join(' ')+'" stroke-width="3" fill="none" stroke="'+c+'"/>'+arr.map((r,i)=>'<circle r="4" cx="'+X(i)+'" cy="'+Y(r[k])+'" fill="'+c+'"><title>'+r[k].toFixed(3)+' m</title></circle>').join('')}
by('chart').innerHTML=svg;by('records').innerHTML=rows}
s.onchange=m.onchange=draw;draw()
</script></html>"""
out=html.replace('RECORDS',json.dumps(data))
Path('road.html').write_text(out)
Path('check.js').write_text('const items={};global.document={getElementById:k=>items[k]??={add(){}}};global.Option=class{};'+out.split('<script>')[1].split('</script>')[0]+"""
for(let k of Object.keys(data))for(let i=201;i<=210;i++){s.value=i;m.value=k;draw();if(!by('records').innerHTML.includes('<tr')||by('chart').innerHTML.includes('NaN'))throw Error(k+' '+i)}
console.log('OK')""")
