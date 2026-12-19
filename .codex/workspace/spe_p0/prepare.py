from pathlib import Path
import re,shutil
root=Path('../../..')
for src,dst in [('src/diffmpc_cbf','diffmpc_cbf_cp'),('examples/metadrive-parallel','metadrive_parallel')]:
 for f in (root/src).rglob('*.py'):
  p=Path(dst)/str(f.relative_to(root/src)).replace('ct-br-spe','ct_br_spe').replace('ct-br','ct_br')
  p.parent.mkdir(exist_ok=True,parents=True)
  s=f.read_text().replace('from diffmpc_cbf','from diffmpc_cbf_cp')
  if dst=='metadrive_parallel':
   s=re.sub(r'^sys.path.append.*$','',s,flags=re.M)
   s=re.sub(r'^from (net|system|env|trainer)\b',lambda m:'from '+('...' if 'ct-br' in str(f) and m[1]!='trainer' else '.')+m[1],s,flags=re.M)
  p.write_text(s)
ck=Path('log/ct-br-spe/ckpt/ckpt.pt')
ck.parent.mkdir(exist_ok=True,parents=True)
shutil.copyfile(root/ck,ck)
w=Path('metadrive_parallel/env/worker.py')
s=w.read_text().replace('                obs, reward, terminated, truncated, info = env.step(action)','''                def snap():
                    return {str(v.name): [*map(float,v.position),float(v.heading_theta),float(v.speed),float(v.LENGTH),float(v.WIDTH)] for v in transitor._traffic[:3]}
                before=snap()
                obs, reward, terminated, truncated, info = env.step(action)
                info.update(before=before,after=snap(),contacts=[])
                if info['crash_vehicle']:
                    from metadrive.utils.utils import get_object_from_node
                    n=env.agent.chassis.node()
                    world=env.engine.physics_world.dynamic_world
                    for contact in world.contactTest(n,True).getContacts():
                        n1,n2=contact.getNode0(),contact.getNode1()
                        if n1.getName()==n2.getName():
                            info['contacts'].append([str(get_object_from_node(n1).name),str(get_object_from_node(n2).name),float(contact.getManifoldPoint().getDistance())])
''')
w.write_text(s)
d=Path('metadrive_parallel/experiments/ct_br_spe')
p=d/'trainer.py'
s=p.read_text().replace('            if (terminateds | truncateds).item(): break\n\n        step = info[0]', '''            import json
            m=self._mpc_eval
            h=b_ls[-1]
            data=dict(k=k,ids=[str(v).split('|')[0] for v in self._env_eval._vids[0]],x=x_curr[0].tolist(),next=ego_states[0].tolist(),action=actions[0].tolist(),status=int(sqp_status.item()),plan=zeta_full[0].tolist(),h=h[0].tolist(),g=m._gamma[0].tolist(),raw=bmv(m._brwt,h.mT).mT[0].tolist(),p=poses[0].tolist(),yaw=headings[0].tolist(),l=lengths[0].tolist(),w=widths[0].tolist(),**{key:info[0][key] for key in ('before','after','contacts')},crash=bool(info[0]['crash_vehicle']))
            with open('trace.jsonl','a') as f: print(json.dumps(data),file=f)
            if (terminateds | truncateds).item(): break

        step = info[0]''').replace('        # metric\n','''        print("LOSS", obj_sums.mean().item(), w2*loss_vc.sum(-1).mean().item(),w3*loss_rd.sum(-1).mean().item(), "START30_SHARE",obj_sums[:30].sum().item()/obj_sums.sum().item())
        # metric
''')
assert 'trace.jsonl' in s
p.write_text(s)
p=d/'main.py'
p.write_text(p.read_text().replace('        trainer.train()', '''        open("trace.jsonl","w").close()
        mpc_eval.load_state_dict(torch.load("log/ct-br-spe/ckpt/ckpt.pt",weights_only=True)["state_dict"])
        print("EVAL",trainer.eval())'''))
