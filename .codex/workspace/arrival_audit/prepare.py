from pathlib import Path
root=Path('../../..')
for source,target in [('src/diffmpc_cbf','diffmpc_cbf_cp'),('examples/metadrive-parallel','drive')]:
 for f in (root/source).rglob('*.py'):
  rel=f.relative_to(root/source)
  if target=='drive' and str(rel) not in ('system.py','net.py') and not (str(rel).startswith(('env/','experiments/ct-br-mle/env/'))):continue
  p=Path(target)/str(rel).replace('experiments/ct-br-mle/env','mle_env')
  p.parent.mkdir(exist_ok=True,parents=True)
  s=f.read_text().replace('from diffmpc_cbf','from diffmpc_cbf_cp').replace('from net import','from .net import')
  if p.name=='worker.py':
   s=s.replace('info = env.step(action)','''info = env.step(action)
                ego=env.agent
                info.update(yellow=bool(ego.on_yellow_continuous_line),white=bool(ego.on_white_continuous_line),sidewalk=bool(ego.crash_sidewalk),onlane=bool(ego.on_lane),actual=[*map(float,ego.position),float(ego.heading_theta),float(ego.speed)])''')
  p.write_text(s)
