from pathlib import Path
import re,subprocess,tempfile
root=Path('../../..').resolve()
base=Path('examples/metadrive-parallel')
worker=base/'env/worker.py'
trainer=base/'experiments/ct-br/trainer.py'
main=base/'experiments/ct-br/main.py'
def original(p): return (root/p).read_text()
def patch(name,changes):
 with tempfile.TemporaryDirectory(dir='.') as work:
  for filename,new in changes.items():
   for folder,data in [('old',original(filename)),('new',new)]:
    p=Path(work)/folder/filename
    p.parent.mkdir(exist_ok=True,parents=True);p.write_text(data)
    compile(data,str(p),'exec')
  r=subprocess.run(['git','diff','--no-index','--','old','new'],cwd=work,capture_output=True,text=True)
  assert r.returncode==1
  path=Path(name+'.patch').resolve()
  path.write_text(re.sub(r'([ab])/(old|new)/',r'\1/',r.stdout))
  subprocess.run(['git','apply','--check','--whitespace=error',str(path)],cwd=root,check=True)
s=original(worker).replace('                else:\n                    throttle = np.clip(mass * a / (4.0 * f_brake), -1.0, 0.0)', '''                else:
                    # Non-reversing Bullet brake input is impulse per physics tick.
                    # Preserve the existing mapping for reverse-enabled vehicles.
                    physics_dt = 1.0 if ego.enable_reverse else float(env.config['physics_world_step_size'])
                    throttle = np.clip(mass * a * physics_dt / (4.0 * f_brake), -1.0, 0.0)''')
patch('brake', {worker:s})
s=original(worker).replace('                result = info\n            \n            elif cmd == \'get_spaces\':','''                result = dict(info, yellow=bool(env.agent.on_yellow_continuous_line),
                              white=bool(env.agent.on_white_continuous_line),
                              on_lane=bool(env.agent.on_lane), sidewalk=bool(env.agent.crash_sidewalk))

            elif cmd == 'get_spaces':''')
assert 'yellow=' in s
local=Path('metadrive_parallel/experiments/ct_br/metrics.py')
t=local.read_text().replace('from ...','from ').replace('from diffmpc_cbf_cp','from diffmpc_cbf')
t=t.replace('        self._mpc.train()\n        _cw','        self._mpc.train()\n        self._mpc._dynamic.eval()\n        _cw')
t=t.replace('            vehicle_slack = []','            vehicle_slack = []\n            measured = []')
t=t.replace('                # solve mpc\n                zeta, sqp_status = self._mpc_eval','                measured.append(x_curr)\n                # solve mpc\n                zeta, sqp_status = self._mpc_eval')
t=t.replace('            reports.append(dict(seed=', '''            actual = torch.cat(measured)[:, None, :]
            pf = torch.cat(pref_ls[start:])[:, :1]
            yaw = torch.cat(psiref_ls[start:])[:, :1]
            _, lat, _ = self._get_lateral_error(actual, pf, yaw)
            reports.append(dict(clean=bool(last["arrive_dest"] and not last["out_of_road"] and not last["crash"]),
                                yellow=last["yellow"], white=last["white"], on_lane=last["on_lane"], sidewalk=last["sidewalk"],
                                lateral_rmse=lat.square().mean().sqrt().item(), mean_speed=actual[..., 3].mean().item(),
                                seed=''')
t=t.replace('for key in ("success",','for key in ("clean", "yellow", "lateral_rmse", "mean_speed", "success",')
t=t.replace('        self._env.reset_async(seeds)','        self._write_log(f"Initial seeds {seeds}", mode="a")\n        self._env.reset_async(seeds)').replace('                self._env.reset_async(seeds, done_ids)','                self._write_log(f"Reset {k}, ids {done_ids.tolist()}, seeds {seeds}", mode="a")\n                self._env.reset_async(seeds, done_ids)')
t=t.replace('crash=bool(last["crash_vehicle"])','crash=bool(last["crash"]), crash_vehicle=bool(last["crash_vehicle"])')
perf=main.with_name('perf.py')
vis=original(perf).replace('def main(seed: int = 42):','@torch.no_grad()\ndef main(seed: int = 42, max_steps: int = 1000):').replace('    mpc.reset()', '    mpc.eval()\n    mpc.reset()').replace('in range(200):','in range(max_steps):')
vis=vis.replace('    print(loss_policy.item())', """    print(dict(seed=env_seed, steps=k+1, capped=not bool((terminateds | truncateds).item()),
               timeout=bool(truncateds.item()), arrived=info[0]['arrive_dest'], crash=info[0]['crash'],
               out=info[0]['out_of_road'], yellow=info[0]['yellow'], completion=info[0]['route_completion'],
               predicted_loss=loss_policy.item()))
    env.close()""")
patch('metrics-v2',{trainer:t,worker:s,main:original(main).replace('eval_nums = 200','eval_nums = 1000'),perf:vis})
