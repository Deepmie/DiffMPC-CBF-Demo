import torch,sys,numpy as np,csv
def load(n):return torch.load(n+'.pt',weights_only=True,map_location='cpu')
def vec(t):return torch.cat([a.flatten() for a in t])
def cos(x,y):return float(x@y/(x.norm()*y.norm())) if min(x.norm(),y.norm())>0 else float('nan')
def report(case):
 names,g=load(case+'/gradients')
 initial=load('safe_arrive')
 theta=initial['state_dict']
 old=load('ckpt_bst')['state_dict']
 def delta(n):return [u-theta[k] for k,u in [(k,load_cached[n][k]) for k in names]]
 load_cached={key:load(case+'/'+key)['state_dict'] for key in ['tracking','safety','momentum','vehicle','road','no_m','nohistory','full']}
 load_cached['old']=old
 gs={**g,'safety':[a+b for a,b in zip(g['vehicle'],g['road'])]}
 for part,key in [('all',''),('C','_cost'),('V','_barrier.vhgm'),('R','_barrier.rdgm')]:
  def v(q):return vec([u for n,u in zip(names,q) if n.startswith(key)])
  gg={n:v(q) for n,q in gs.items()}
  d={n:v(delta(n)) for n in load_cached}
  assert torch.allclose(gg['delta'],d['full'])
  values={'case':case,'part':part,**{'norm_'+k:u.norm().item() for k,u in gg.items()},
  'cos_track_safety':cos(gg['tracking'],gg['safety']),'dot_track_update':float(gg['tracking']@gg['delta']),'dot_safety_update':float(gg['safety']@gg['delta']),
  'cos_full_history':cos(d['full'],d['momentum']),'cos_full_old':cos(d['full'],d['old']),'cos_full_neggrad':cos(d['full'],-gg['total']),
  **{'reldiff_'+n:float((u-d['full']).norm()/d['full'].norm()) for n,u in d.items()}}
  yield values
out=[r for key in sys.argv[1:] for r in report(key)]
with open('gradient_summary.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
for r in out:print(r['case'],r['part'],*(f'{r[k]:.5g}' for k in ['norm_tracking','norm_vehicle','norm_road','cos_track_safety','cos_full_history','cos_full_old','cos_full_neggrad','reldiff_tracking','dot_track_update','dot_safety_update']))
