"""Single-file chart for the recorded simulation data."""
from analysis import *
d={}
for tag in ['base','slow']:
    out={}
    rows=list(csv.DictReader(open(tag+'_steps.csv')))
    for rec in csv.DictReader(open(tag+'_summary.csv')):
        name=rec['seed']
        js=[r for r in rows if r['seed']==name]
        # Fix one side for the entire trace so the signs have a consistent meaning.
        ii=int(rec['side']=='right')
        seq=read(tag)[int(name)]
        series=[]
        for r,row in zip(seq,js):
            series.append([r['k'],round(r['b'][1][3+ii],4),round(road(r,r['actual'])[ii],4),r['st'],round(float(row['road_loss']),8),round(r['x'][3],3)])
        out[name]=[rec['outcome'],rec['side'],rec['converged'],series]
    d[tag]=out
Path('episodes.html').write_text("""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>环岛评估 | 道路余量</title><style>
body{margin:4% auto;width:92%;max-width:1050px;font:16px/1.6 system-ui;color:#182d3a}h1{font-size:26px}button,select{padding:.4em .75em;border-radius:6px;background:white;border:1px solid #ccd7dd;font-size:15px;margin:3px;cursor:pointer}button.active{color:white;background:#12384a}b{font-weight:600}svg{width:100%;touch-action:pan-y}#readout{font-variant-numeric:tabular-nums;background:#f2f6f7;padding:12px;border-radius:8px}small{color:#526579}i{font-style:normal;margin-right:15px}#head{font-size:19px;margin:18px 0 8px}</style>
<h1>MetaDrive 环岛实验 · 下一步道路余量</h1>
<div>参考速度 <select id=tag><option value=base>10 m/s</option><option value=slow>8 m/s</option></select>
<select id=range><option value=20>末尾 20 步</option><option value=500>完整回合</option></select></div>
<div id=seeds></div><div id=head></div>
<i style="color:#006ca3">━ MPC 预测</i><i style="color:#bd460b">━ 模拟器姿态重算</i><i style="background:#ffe3e5">　</i>未收敛
<svg id=chart viewBox="0 0 940 360" aria-label="道路余量变化曲线"></svg>
<div id=readout></div>
<p><small>横轴为控制步 k，纵轴为道路 Barrier 余量（米）。图中始终采用终止时余量较小的一侧。同一参考截面上，分别代入规划和执行后读到的姿态，均已扣除 0.15 米裕量。负值表示超出模型安全边界，实际压线由环境给出。道路损失为当前规划内两侧负余量的平方和按 16 个节点取均值，含权重 0.5。未收敛步不进入损失。移动指针可读数。</small></p>
<script>
const data=DATAJSON,el=id=>document.getElementById(id),colors=['','#006ca3','#bd460b'],labels={arrive:'安全到达',out:'出界',yellow:'压黄线',white:'压白线',crash:'碰撞',timeout:'超时',pending:'进行中'}
let seed='201'
function show(){
const entries=data[el('tag').value], [status,side,valid,seq]=entries[seed],rows=seq.slice(-Number(el('range').value)),n=rows.length
el('seeds').innerHTML=''
for(let [s,[res]] of Object.entries(entries)){let b=document.createElement('button');b.textContent=s+' '+labels[res];if(s===seed)b.className='active';b.onclick=()=>{seed=s;show()};el('seeds').append(b)}
el('head').textContent='场景 '+seed+' · '+(side==='left'?'左':'右')+'侧 · SQP 收敛 '+valid+' / '+seq.length+' 步'
let vals=rows.flatMap(r=>r.slice(1,3)),lo=Math.min(0,...vals)-.12,hi=Math.max(.15,...vals)+.12
const X=i=>68+842*i/(n-1),Y=v=>308-(v-lo)*286/(hi-lo)
let h=''
rows.forEach((r,i)=>{if(r[3]!=='CONVERGED')h+='<rect x="'+X(i-.5)+'" width="'+(842/(n-1))+'" y="22" height="286" fill="#ffe3e5"/>'})
function grid(v,zero){h+='<path stroke="'+(zero?'#617787':'#e3e8eb')+'" d="M 56 '+Y(v)+' H 920"/><text fill="#526579" x="47" y="'+(Y(v)+5)+'" text-anchor="end">'+v.toFixed(2)+'</text>'}
for(let i=0;i<=5;i++){let v=lo+(hi-lo)*i/5;if(Math.abs(v)>(hi-lo)*.075)grid(v,false)}grid(0,true)
for(let i=0;i<=6;i++){let j=Math.round(i*(n-1)/6);h+='<text text-anchor="middle" x="'+X(j)+'" y="335">'+rows[j][0]+'</text>'}
for(let j of [1,2])h+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="2.8" points="'+rows.map((r,i)=>X(i)+','+Y(r[j])).join(' ')+'"/>'
let svg=el('chart');svg.innerHTML=h+'<path id=cursor stroke="#33434a" stroke-dasharray="4,3"/>'
function view(i){let [k,p,a,st,loss,v]=rows[i];el('cursor').setAttribute('d','M '+X(i)+' 22 V 308');el('readout').textContent='k = '+k+'　速度 '+v+' m/s　预测 '+p+' m　重算 '+a+' m　'+st+'　道路损失 '+(st==='CONVERGED'?loss:'已排除')}
svg.onpointermove=e=>{let b=svg.getBoundingClientRect(),i=Math.round(((e.clientX-b.left)/b.width*940-68)/842*(n-1));view(Math.min(n-1,Math.max(i,0)))};view(n-1)}
el('tag').onchange=el('range').onchange=show;show()
</script></html>""".replace('DATAJSON',json.dumps(d,separators=(',',':'))))
