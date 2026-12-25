from pathlib import Path
import difflib
root=Path('../../..')
rel=Path('examples/metadrive-parallel/experiments/ct-br-mle')
def edit(s,a,b):
    if s.count(a)!=1: raise RuntimeError(a)
    return s.replace(a,b)
def trainer(src):
    s=src.replace('import shutil','import json')
    s=edit(s,'class Trainer:',Path('routing.py').read_text().split('import torch\n')[1].strip()+'\n\n\nclass Trainer:')
    s=edit(s,"            checkpoint_path: str = './log/ct-br-mle/ckpt',","""            checkpoint_path: str = './log/ct-br-mle/ckpt',
            loss_mode: str = 'joint',
            barrier_lr: Optional[float] = None,""")
    s=edit(s,'        self._lr = lr','''        self._lr = lr
        self._barrier_lr = lr if barrier_lr is None else barrier_lr
        if loss_mode not in ('joint', 'split', 'masked', 'guarded'):
            raise ValueError(f'Unknown loss mode: {loss_mode}')
        self._loss_mode = loss_mode
        self._split = loss_mode in ('split', 'guarded')
        self._mask_reference = loss_mode in ('masked', 'guarded')''')
    i=s.index('        self._train_log_path =')
    j=s.index('        self._nx =',i)
    s=s[:i]+'''        run = loss_mode + '_' + datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self._ckpt_path = os.path.join(checkpoint_path, run)
        os.makedirs(self._ckpt_path, exist_ok=False)
        self._train_log_path = os.path.join(self._ckpt_path, os.path.basename(train_log_path))
        print(f'Checkpoints and logs: {self._ckpt_path}')

'''+s[j:]
    i=s.index('        if os.path.exists(tensorboard_log_path)')
    j=s.index('        self._writer =',i)
    s=s[:i]+'''        tensorboard_log_path = os.path.join(tensorboard_log_path, run)
'''+s[j:]
    s=edit(s,'        optimizer = torch.optim.Adam(list(self._mpc._cost.parameters()) + list(self._mpc._barrier.parameters()), lr=self._lr)','''        optimizer = torch.optim.Adam([
            {'params': self._mpc._cost.parameters(), 'lr': self._lr},
            {'params': self._mpc._barrier.parameters(), 'lr': self._barrier_lr},
        ])
        best_score = None''')
    s=edit(s,'            # Collect Data','''            ref_keep = None
            if self._mask_reference:
                ref_keep = torch.ones_like(vref_ts, dtype=torch.bool)
            # Collect Data''')
    s=edit(s,'                valid_ts[k, ids]    = valid.clone()', '''                if ref_keep is not None:
                    # Hold the mask fixed when differentiating. Stop from the first
                    # questionable future node, regardless of later re-entry.
                    with torch.no_grad():
                        ref = torch.cat([prefs, psirefs, vrefs], dim=-1)
                        h = self._mpc._barrier(ref, self._mpc.tcon(params['barrier'], 'full'))
                        danger = (h[:, 1:, :self._nobs] < 0.5).any(-1) | (h[:, 1:, self._nobs:] < 0.2).any(-1)
                        ref_keep[k, ids, 1:, 0] = danger.cumsum(dim=1) == 0
                valid_ts[k, ids]    = valid.clone()''')
    s=edit(s,'            loss_track = self._valid_mean(objs.mean(dim=(2, 3)), valid_ts)','''            raw_track = self._valid_mean(objs.mean(dim=(2, 3)), valid_ts)
            loss_track = raw_track if ref_keep is None else self._valid_mean(
                objs.masked_fill(~ref_keep, 0).mean(dim=(2, 3)), valid_ts)
            self._writer.add_scalar('train/unmasked_track', raw_track.item(), epoch)''')
    s=edit(s,'            loss_policy = w1 * loss_track + w2 * loss_vc + w3 * loss_rd','''            safety = w2 * loss_vc + w3 * loss_rd
            # Keep a common reporting metric, independent of the chosen routing.
            loss_policy = w1 * raw_track + safety''')
    s=edit(s,'            lstk = loss_track.detach().item()',"""            lstk = raw_track.detach().item()
            self._writer.add_scalar('train/tracking_objective', loss_track.item(), epoch)""")
    s=edit(s,'            rkrd_mean = self._valid_mean(rkvc, valid_ts).detach().item()',"""            rkrd_mean = self._valid_mean(rkrd, valid_ts).detach().item()
            score = tuple(outcomes[epoch][k] for k in ('safe_arrive', 'completion', 'sqp_sr'))
            if best_score is None or score > best_score:
                best_score = score
                self.save_ckpt(epoch, optimizer, outcomes[epoch], lsply, path='best_rollout.pt')
            with torch.no_grad(), open(os.path.join(self._ckpt_path, 'scenarios.jsonl'), 'a') as f:
                for j, step in enumerate(steps):
                    count = int(episode_lens[j])
                    keep = valid_ts[:count, j]
                    row = dict(epoch=epoch, seed=self._train_start_seed+j, mode=self._loss_mode,
                               steps=count, valid=int(keep.sum()), out=bool(step['out_of_road']),
                               crash=bool(step['crash']), completion=float(step['route_completion']),
                               safe=bool(step['arrive_dest'] and not step['crash'] and not step['out_of_road']),
                               last10_invalid=int((~keep[-10:]).sum()),
                               last10_road_warnings=int(((rkrd[:count, j] > 0) & keep)[-10:].sum()))
                    f.write(json.dumps(row) + '\\n')""")
    s=edit(s,'''            optimizer.zero_grad()
            loss_policy.backward()''','''            optimizer.zero_grad(set_to_none=True)
            if self._split:
                split_backward(self._mpc._cost, self._mpc._barrier, w1 * loss_track, safety)
            else:
                (w1 * loss_track + safety).backward()''')
    return s
out=[]
for name in ['trainer.py','main.py']:
 p=rel/name
 src=(root/p).read_text()
 new=trainer(src) if name=='trainer.py' else edit(src,'        lr = 5e-4,',"""        lr = 5e-4,
        barrier_lr = 5e-4,
        loss_mode = 'split',  # joint, split, masked, guarded""")
 out.extend(difflib.unified_diff(src.splitlines(True),new.splitlines(True),'a/'+str(p),'b/'+str(p)))
 if name=='trainer.py':
    Path('mle/split_trainer.py').write_text(new.replace('from diffmpc_cbf','from diffmpc_cbf_cp').replace('from env import','from .env import').replace('from system import','from .system import'))
Path('split.patch').write_text(''.join(out))
