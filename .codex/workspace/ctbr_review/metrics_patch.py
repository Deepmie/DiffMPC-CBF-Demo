from pathlib import Path
import subprocess, tempfile,re
root=Path('../../..').resolve()
target=Path('examples/metadrive-parallel/experiments/ct-br/trainer.py')
def add_metrics(s):
 s=s.replace('import shutil','import json').replace('        if not os.path.exists(self._ckpt_path): os.mkdir(self._ckpt_path)','        os.makedirs(self._ckpt_path, exist_ok=True)')
 s=s.replace('        if os.path.exists(tensorboard_log_path):\n            shutil.rmtree(tensorboard_log_path)\n','')
 s=s.replace('                loss_policy.backward()\n                optimizer.step()', '''                if valid.any() and loss_policy.requires_grad:
                    loss_policy.backward()
                    optimizer.step()''')
 s=s.replace("                self._write_log(f'Train {k}, policy: {loss_policy:4f}', mode='a')", """                valid_n = int(valid.sum())
                mean_loss = loss_policy.item() / (valid_n * (self._T + 1)) if valid_n else None
                self._write_log(f'Train {k}, valid={valid_n}/{valid.numel()}, mean_policy={mean_loss}', mode='a')""")
 s=s.replace('                if (update_nums + 1) % 10 == 0:\n                    lsply_el = self.eval()\n                    self.save_ckpt()', '''                if update_nums % 10 == 0 or k + 1 + self._buffer_size // self._bsz > self._N:
                    lsply_el = self.eval(update_nums)
                    self.save_ckpt(update_nums)''')
 a=s.index('    def eval(')
 b=s.index('        _bsz: int = 1',a)
 s=s[:a]+'''    def eval(self, update: int = 0) -> float:
        self._mpc_eval.eval()
        try:
            with torch.no_grad():
                return self._eval(update)
        finally:
            self._mpc.train()
            self._mpc._dynamic.eval()

    def _eval(self, update: int) -> float:
'''+s[b:]
 s=s.replace('        for seed in self._envseed_test:', '''        reports = []
        for seed in self._envseed_test:
            start = len(x_ls)
            episode_return = 0.
            failures = 0
            vehicle_slack = []''')
 s=s.replace('                # get ego next state\n                self._env_eval.get_ego_state_async()\n                ego_states = self._env_eval.recv_egostate() # (b, nx)', '''                episode_return += rewards.item()
                failures += int(sqp_status.item() != SQPStatus.CONVERGED.value)
                vehicle_slack.append(zeta_full[:, :self._mpc_eval._Tm, self._ntau:self._ntau+self._nobs].amax())''')
 s=s.replace('                if (terminateds | truncateds).item(): break','''                if (terminateds | truncateds).item():
                    break
            last = info[0]
            reports.append(dict(seed=seed, update=update, start=start, steps=k+1,
                                timeout=bool(truncateds.item()),
                                capped=not bool((terminateds | truncateds).item()),
                                success=bool(last["arrive_dest"]), crash=bool(last["crash_vehicle"]),
                                out=bool(last["out_of_road"]), completion=float(last["route_completion"]),
                                reward=episode_return, sqp_failed=failures,
                                slack_steps=int((torch.stack(vehicle_slack) > 1e-4).sum())))''')
 s=s.replace('        return loss_policy.item()\n\n    def save_ckpt(self):', '''        pred = w1 * obj_sums.squeeze(-1) + w2 * safe_sums.sum(-1)
        for row in reports:
            start = row.pop("start")
            segment = slice(start, start + row["steps"])
            row.update(predicted_loss=pred[segment].mean().item(),
                       vehicle_penalty=safe_sums[segment, :, :self._nobs].sum(-1).mean().item(),
                       predicted_overlap_steps=int((b_ts[segment, :, :self._nobs].amin((1, 2)) < 0).sum()))
            self._write_log("Scenario " + json.dumps(row), mode="a")
        for key in ("success", "crash", "out", "capped", "completion", "reward", "sqp_failed"):
            self._writer.add_scalar("closed_loop/" + key, np.mean([r[key] for r in reports]), update)
        return loss_policy.item()  # keep historical, step-weighted loss for comparison

    def save_ckpt(self, update: int):''')
 s=s.replace("            'state_dict': self._mpc.state_dict(),","            'state_dict': self._mpc.state_dict(),\n            'update': update,").replace("        torch.save(ckpt, os.path.join(self._ckpt_path, 'ckpt.pt'))","        torch.save(ckpt, os.path.join(self._ckpt_path, f'update_{update}.pt'))\n        torch.save(ckpt, os.path.join(self._ckpt_path, 'ckpt.pt'))")
 return s
with tempfile.TemporaryDirectory(dir='.') as d:
 original=(root/target).read_text()
 for folder,data in [('old',original),('new',add_metrics(original))]:
  out=Path(d)/folder/target;out.parent.mkdir(parents=True);out.write_text(data)
 r=subprocess.run(['git','diff','--no-index','--','old','new'],cwd=d,capture_output=True,text=True)
 assert r.returncode==1
 patch=Path('ctbr-metrics.patch').resolve()
 patch.write_text(re.sub(r'([ab])/(old|new)/',r'\1/',r.stdout))
 subprocess.run(['git','apply','--check','--whitespace=error',str(patch)],cwd=root,check=True)
p=Path('metadrive_parallel/experiments/ct_br/trainer.py')
p.with_name('metrics.py').write_text(add_metrics(p.read_text()))
