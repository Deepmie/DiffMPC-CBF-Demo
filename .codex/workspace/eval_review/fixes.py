from pathlib import Path
import re, subprocess
root=Path('../../..')
solver=Path('src/diffmpc_cbf/diffmpc_cbf_parallel.py')
example=Path('examples/metadrive-parallel')
changes={}
def edit(path,*edits):
 s=(root/path).read_text()
 for before,after in edits:
  assert s.count(before)==1,before
  s=s.replace(before,after)
 changes[path]=s
edit(solver,('heading_curv(_zeta[..., :self._ntau]', 'heading_curv(_zeta[:, :self._T, :self._ntau]'))
edit(example/'env/transitor.py',('        self._traffic.sort(','''        # Trigger traffic can appear or leave after reset.
        self._traffic = list(self._env.engine.traffic_manager.traffic_vehicles)
        self._traffic.sort('''))
edit(example/'trainer.py',
 ('import os\nimport shutil','import json'),
 ('        self._normalizer = self._bsz * dybuffer_size * (self._T + 1)','''        if buffer_size <= 0 or dybuffer_size <= 0 or buffer_size % self._bsz or dybuffer_size % buffer_size:
            raise ValueError("Buffer sizes count samples. Align them with batch and update boundaries.")
        self._normalizer = dybuffer_size * (self._T + 1)'''),
 ('        if os.path.exists(tensorboard_log_path):\n            shutil.rmtree(tensorboard_log_path)\n',''),
 ('        self._env.reset_async(seeds)','        self._write_log(f"Training seeds {seeds}", mode="a")\n        self._env.reset_async(seeds)'),
 ('                self._env.reset_async(seeds, done_ids)','                self._write_log(f"Reset at {k+1}, ids {done_ids.tolist()}, seeds {seeds}", mode="a")\n                self._env.reset_async(seeds, done_ids)'),
 ('                loss_policy_partial.backward()','                if valid.any() and loss_policy_partial.requires_grad:\n                    loss_policy_partial.backward()'),
 ('                if (update_nums + 1) % 10 == 0:', '                if update_nums % 10 == 0:'),
 ('        self._mpc_eval.eval()\n        with torch.no_grad():\n            res = self._eval()\n        self._mpc.train()\n        return res','''        self._mpc_eval.eval()
        try:
            with torch.no_grad():
                return self._eval()
        finally:
            self._mpc.train()'''),
 ('        for seed in self._envseed_test:', '''        reports = []
        for seed in self._envseed_test:
            start = len(x_ls)
            episode_return = 0.
            status = []'''),
 ('                # get ego next state\n                self._env_eval', '''                episode_return += rewards.item()
                status.append(sqp_status.item())
                # get ego next state
                self._env_eval'''),
 ('                if (terminateds | truncateds).item(): break','''                if (terminateds | truncateds).item(): break
            reports.append(dict(seed=seed, start=start, stop=len(x_ls), steps=len(status),
                                reward=episode_return, sqp_failed=sum(i != SQPStatus.CONVERGED.value for i in status),
                                terminated=bool(terminateds.item()), truncated=bool(truncateds.item()),
                                crash=bool(info[0].get('crash_vehicle')), out=bool(info[0].get('out_of_road')),
                                success=bool(info[0].get('arrive_dest'))))'''),
 ('        loss_policy = w1 * obj_sums.mean() + w2 * safe_sums.mean()', '''        # Report all solutions. Keep a separate SQP failure count.
        predicted = (w1 * obj_sums.squeeze(-1) + w2 * safe_sums.sum(-1)).mean(1)
        _, actual_en, actual_yaw = self._get_lateral_error(x_curr_ts[:, None], pref_ts[:, :1], psiref_ts[:, :1])
        def rms(values):
            return values.square().mean().sqrt().item()'''),
 ('        loss_dynamic = x_deltas.square().mean()\n        return loss_policy.item(), loss_dynamic.item()', '''        for row in reports:
            window = slice(row.pop('start'), row.pop('stop'))
            row.update(predicted=predicted[window].mean().item(), dynamics=x_deltas[window].square().mean().item(),
                       lateral_rmse=rms(actual_en[window]), yaw_rmse=rms(actual_yaw[window]),
                       speed_rmse=rms(x_curr_ts[window, 3] - self._vref))
            self._write_log("EvalScenario " + json.dumps(row), mode="a")
        return tuple(float(np.mean([r[key] for r in reports])) for key in ('predicted', 'dynamics'))'''))
for p,s in changes.items():
 for name,data in [('old',(root/p).read_text()),('new',s)]:
  out=Path('fix')/name/p
  out.parent.mkdir(exist_ok=True,parents=True)
  out.write_text(data)
diff=subprocess.run(['git','diff','--no-index','--','old','new'],cwd='fix',capture_output=True,text=True)
assert diff.returncode==1
Path('eval-fixes.patch').write_text(re.sub(r'([ab])/(old|new)/',r'\1/',diff.stdout))
subprocess.run(['git','apply','--check','--whitespace=error',str(Path('eval-fixes.patch').resolve())],cwd=root,check=True)
