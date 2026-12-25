from pathlib import Path
root=Path('../../..')
for source,target in [('src/diffmpc_cbf','diffmpc_cbf_cp'),('examples/metadrive-parallel/experiments/ct-br-spe','drive')]:
 for f in (root/source).rglob('*.py'):
  rel=f.relative_to(root/source)
  if '_versions' in rel.parts or rel.name.startswith('perf') or rel.name=='main.py':continue
  p=Path(target)/rel
  p.parent.mkdir(exist_ok=True,parents=True)
  s=f.read_text().replace('from diffmpc_cbf','from diffmpc_cbf_cp').replace('from net import','from .net import').replace('from env import','from .env import').replace('from system import','from .system import')
  if p.name=='worker.py':
   s=s.replace('obs, reward, terminated, truncated, info = env.step(action)','''def snap():
                    return {str(v.name): [*map(float,v.position),float(v.heading_theta),float(v.speed),float(v.LENGTH),float(v.WIDTH)] for v in transitor._traffic}
                before=snap()
                ego=env.agent
                lane=str(ego.lane.index)
                obs, reward, terminated, truncated, info = env.step(action)
                info.update(before=before,after=snap(),contacts=[],lane=lane,yellow=bool(ego.on_yellow_continuous_line),white=bool(ego.on_white_continuous_line),sidewalk=bool(ego.crash_sidewalk),onlane=bool(ego.on_lane),actual=[*map(float,ego.position),float(ego.heading_theta),float(ego.speed)])
                if info['crash_vehicle']:
                    from metadrive.utils.utils import get_object_from_node
                    n=env.agent.chassis.node()
                    world=env.engine.physics_world.dynamic_world
                    for contact in world.contactTest(n,True).getContacts():
                        n1,n2=contact.getNode0(),contact.getNode1()
                        if n1.getName()==n2.getName():
                            info['contacts'].append([str(get_object_from_node(n1).name),str(get_object_from_node(n2).name),float(contact.getManifoldPoint().getDistance())])''')
  p.write_text(s)
p=Path('drive/system.py')
s=p.read_text().replace('v_oth[:, :-1] = pvc[:, 1:] - pvc[:, :-1]', 'v_oth[:, :-1] = (pvc[:, 1:] - pvc[:, :-1]) / (0.1 if FIX else 1.0)')
p.write_text('import os\nFIX = "FIX" in os.environ\n'+s)
p=Path('drive/env/transitor.py')
p.write_text(p.read_text().replace('        if reachable:', '''        import os
        now = self._env.episode_step
        if "WINDOW" in os.environ:
            start,end,speed=map(float,os.environ["WINDOW"].split(","))
            self._vref = speed if start <= now < end else 10.
        if reachable:'''))
