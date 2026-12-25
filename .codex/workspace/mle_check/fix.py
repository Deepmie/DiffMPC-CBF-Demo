from pathlib import Path
def replace(s,a,b):
    assert s.count(a)==1, a
    return s.replace(a,b)
s=Path('pristine/main.py').read_text()
s=replace(s,'import random','import random\nfrom pathlib import Path\nfrom datetime import datetime')
s=replace(s,'        two_order_mode', '        slack_weight   = [1e3, 1e3],\n        two_order_mode')
s=replace(s,"    # build Trainer","    run_dir = Path('log/ct-br-mle') / EXPNAME / datetime.now().strftime('%Y%m%d-%H%M%S-%f')\n    print(f'Training output: {run_dir}')\n    # build Trainer")
s=replace(s,"        tensorboard_log_path = f'./log/ct-br-mle/{EXPNAME}',","        train_log_path = str(run_dir / 'train.txt'),\n        tensorboard_log_path = str(run_dir / 'events'),\n        checkpoint_path = str(run_dir / 'ckpt'),")
i=s.index('    cost    =')
j=s.index('    try:\n        trainer.train()')
s=s[:i]+'    trainer = None\n    try:\n'+''.join(('    '+l if l.strip() else '\n') for l in s[i:j].splitlines(keepends=True))+s[j+len('    try:\n'):]
s=s.replace('        trainer._writer.close()', '        if trainer is not None:\n            trainer._writer.close()')
Path('mle/main.py').write_text(s)
s=Path('pristine/trainer.py').read_text().replace('import shutil','import math')
s=replace(s,'        if os.path.exists(self._ckpt_path): shutil.rmtree(self._ckpt_path)\n        os.mkdir(self._ckpt_path)','        os.makedirs(self._ckpt_path, exist_ok=False)')
s=replace(s,'        if os.path.exists(tensorboard_log_path):\n            shutil.rmtree(tensorboard_log_path)\n        \n','')
s=s.replace('        self._mpc.train()','        self._mpc.train()\n        self._mpc._dynamic.eval()')
s=s.replace("        loss_bst = float('inf')","        loss_bst = float('inf')\n        best_score = None")
s=s.replace('self._mpc._zeros(self._N, self._bsz) # (N, b)','torch.zeros(self._N, self._bsz, dtype=torch.bool, device=self._device)')
s=replace(s,'self._mpc._zeros(self._N, self._bsz, self._T+1, 1) # (N, b, nh)','self._mpc._zeros(self._N, self._bsz, self._nobs) # (N, b, nh)')
i=s.index('                vids: Tensor')
j=s.index('                for i, item',i)
s=s[:i]+'''                # zeta and params use local batch rows. Only buffer indices use global ids.
                active = torch.as_tensor(ids, dtype=torch.long, device=self._device)
                keep_ids = active[valid]
                valid_ts[k, active] = valid
                if keep_ids.numel():
                    x = zeta_full[..., :self._nx]
                    br = self._mpc._barrier.forward(x, self._mpc.tcon(params['barrier'], 'full'))
                    x_ts[k, keep_ids] = x[valid]
                    b_ts[k, keep_ids] = br[valid]
                    pref_ts[k, keep_ids] = prefs[valid]
                    psiref_ts[k, keep_ids] = psirefs[valid]
                    vref_ts[k, keep_ids] = vrefs[valid]
                    mask_ts[k, keep_ids] = masks[valid]
                episode_lens[active] += 1
                converged_nums[active] += valid.to(converged_nums.dtype)
'''+s[j:]
s=s.replace('episode_lens.mean()', 'episode_lens.to(self._dtype).mean()')
s=s.replace('            # objective','''            if not valid_ts.any():
                raise RuntimeError(f'Epoch {epoch} has no converged steps: {outcomes[-1]}')
            # objective''')
s=replace(s,'loss_track = (objs.sum(dim=(0, 2, 3)) / episode_lens).mean()', 'loss_track = self._valid_mean(objs.mean(dim=(2, 3)), valid_ts)')
s=s.replace('rkvc, beta=', 'rkvc, valid_ts, beta=').replace('rkrd, beta=', 'rkrd, valid_ts, beta=')
s=s.replace('rkvc.mean()', 'self._valid_mean(rkvc, valid_ts)').replace('rkrd.mean()', 'self._valid_mean(rkrd, valid_ts)')
s=replace(s,'            if lsply < loss_bst:', '''            if not math.isfinite(lsply):
                raise FloatingPointError(f'Non-finite loss in epoch {epoch}')
            score = tuple(outcomes[-1][name] for name in ('safe_arrive', 'completion', 'sqp_sr'))
            if best_score is None or score > best_score:
                best_score = score
                self.save_ckpt(epoch, optimizer, outcomes[-1], lsply, path='best_rollout.pt')
            if lsply < loss_bst:''')
s=replace(s,'            optimizer.step()', '''            torch.nn.utils.clip_grad_norm_(self._mpc.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            self.save_ckpt(epoch, optimizer, path='latest.pt')
            self._write_log(f'{outcomes[-1]}, converged per scenario: {converged_nums.tolist()}', mode='a')''')
s=s.replace("        self.save_ckpt(epoch, optimizer, outcomes[epoch], lsply, path=f'latest.pt')\n",'')
i=s.index('    def _get_risk_loss(')
j=s.index('    @property',i)
s=s[:i]+'''    @staticmethod
    def _valid_mean(values: Tensor, valid: Tensor) -> Tensor:
        counts = valid.sum(dim=0)
        per_env = values.masked_fill(~valid, 0).sum(dim=0) / counts.clamp_min(1)
        return per_env[counts > 0].mean()

    def _get_risk_loss(self, risk_step: Tensor, valid: Tensor, beta: float=0.7, topk: float=0.1) -> Tensor:
        # Equal weight per scenario, independent of episode duration and padding.
        losses = []
        for risk, keep in zip(risk_step.T, valid.T):
            values = risk[keep]
            if values.numel():
                k = max(1, math.ceil(topk * values.numel()))
                losses.append((1 - beta) * values.mean() + beta * values.topk(k).values.mean())
        if not losses:
            raise ValueError('No valid SQP steps')
        return torch.stack(losses).mean()

'''+s[j:]
Path('mle/trainer.py').write_text(s)
