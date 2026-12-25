from common import *
a=load('base')
p={**np.load('preds.npz'),**np.load('rich.npz')}
h=[margin(p[k],a['r'][:,1:]).min(2).round(4) for k in ('mpc','mlp','actual','real')]
data={}
for i in np.flatnonzero(a['valid']):
    data.setdefault(str(a['seed'][i]),{})[str(a['k'][i])]=[v[i].tolist() for v in h]
html="""<!DOCTYPE html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>道路余量重放</title><style>
body{background:#f6f7f9;color:#162941;font:16px/1.6 system-ui;margin:3% auto;padding:0 14px;max-width:985px}
article{background:white;padding:2.8%;border-radius:14px}h1{font-size:1.6em;margin:0}
select,button{border:1px solid #aebccb;background:white;color:inherit;font:inherit;padding:3px 9px;border-radius:6px}button{cursor:pointer}
svg{width:100%}small{color:#485c73}#values{display:flex;flex-wrap:wrap;gap:15px;font-size:15px}
</style><article>
<h1>同一起点，未来 1.5 秒的道路余量</h1>
<small>参考速度 10 m/s · 只展示 SQP 已收敛的起点 · 余量单位为米</small>
<p>场景 <select id=s></select> 起始步 <select id=k></select>
<button id=back>上一步</button> <button id=next>下一步</button> <label><input type=checkbox id=closed>显示重规划实测</label></p>
<div id=values></div>
<svg id=plot viewBox="0 0 940 400"></svg>
<small>各条曲线取每一步左右道路余量的较小值，图例给出曲线最低值。虚线是 0.20 m 预警阈值。仿真提前结束时实测曲线在终止处截断，预测仍显示全程。重规划只与原计划共享首个动作，后续动作可能改变。各条曲线统一使用起点的道路参考。</small>
</article><script>
const D=DATA;
const [s,k,back,next,closed,plot,values]=['s','k','back','next','closed','plot','values'].map(x=>document.getElementById(x))
const fill=(el,obj)=>el.innerHTML=Object.keys(obj).map(v=>'<option>'+v+'</option>').join('')
function draw(){
back.disabled=k.selectedIndex===0;next.disabled=k.selectedIndex===k.length-1
let series=D[s.value][k.value].slice(0,closed.checked?4:3).map(a=>a.filter(v=>v!==null))
let lo=Math.min(-.1,...series.flat())-.04,hi=Math.max(.4,...series.flat())+.04
let x=i=>70+i*60,y=v=>350-(v-lo)/(hi-lo)*320
let svg='',info=''
for(let j=0;j<=5;j++){let v=lo+(hi-lo)*j/5;svg+='<path d="M60 '+y(v)+'h860" stroke="#e3e8ee"/><text x="5" y="'+(y(v)+5)+'">'+v.toFixed(2)+'</text>'}
for(let j=0;j<15;j++)svg+='<text text-anchor="middle" x="'+x(j)+'" y="376">'+((j+1)*.1).toFixed(1)+'s</text>'
svg+='<path d="M60 '+y(0)+'h860" stroke="#8297b2"/><path d="M60 '+y(.2)+'h860" stroke="#c04237" stroke-dasharray="5 4"/>'
series.forEach((a,j)=>{
let c=['#a74908','#2466c0','#007864','#9046af'][j],name=['原 MPC','残差网络','按计划实测','重规划实测'][j]
info+='<b style="color:'+c+'">'+name+' '+Math.min(...a).toFixed(3)+' m</b>'
svg+='<polyline stroke="'+c+'" fill="none" stroke-width="'+(j===1?5:2)+'" points="'+a.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>'
a.forEach((v,i)=>svg+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(j===2?4:3)+'" fill="'+c+'"><title>'+name+' '+v+' m</title></circle>')
})
values.innerHTML=info;plot.innerHTML=svg
}
fill(s,D);s.value='206';s.onchange=()=>{fill(k,D[s.value]);draw()};s.onchange();k.value='61';draw()
k.onchange=closed.onchange=draw;back.onclick=()=>{k.selectedIndex--;draw()};next.onclick=()=>{k.selectedIndex++;draw()}
</script></html>"""
Path('road.html').write_text(html.replace('DATA',json.dumps(data,separators=(',',':')).replace('NaN','null')))
