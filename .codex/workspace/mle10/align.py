"""Build a reviewable training entry patch without modifying the repository sources."""
import difflib
from pathlib import Path
rel=Path('examples/metadrive-parallel/experiments/ct-br-mle')
diff=[]
def replace(s,old,new):
    assert old in s,old
    return s.replace(old,new)

def main(s):
    s=replace(s,'import sys','from pathlib import Path\nfrom datetime import datetime\nimport sys')
    s=replace(s,'def main(seed: int = 42):',"""def main(seed: int = 42, *, start_seed=201, epochs=1, horizon=500, learning_rate=1e-5,
         init_from='log/ct-br-spe/ckpt/epoch_199.pt', output_root='log/ct-br-mle'):
    # Load weights only. The first rollout can be compared with perf-mle.py.
    weights = torch.load(init_from, map_location='cpu', weights_only=True)['state_dict'] if init_from else None
    run = Path(output_root) / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True, exist_ok=False)
    print('Run directory', run)""")
    s=replace(s,'L: float  = 4.51','L: float  = 4.515')
    s=replace(s,'train_start_seed: int = 203','train_start_seed: int = start_seed')
    s=replace(s,'        seeds = seeds,','        aref = 2.5,\n        seeds = seeds,')
    s=replace(s,'T, L, delta_t, eps, device, dtype)','T, 2.46894, 1.4166, delta_t, 0.55, eps, device, dtype)')
    s=replace(s,'m, L, W, eps, device, dtype)','m, L, W, eps, delta_t, 0.15, device, dtype)')
    s=replace(s,'[-5.0, -pi/4]', '[-5.0, -40 * pi / 180]')
    s=replace(s,'[ 5.0,  pi/4]', '[ 2.8,  40 * pi / 180]')
    s=replace(s,"        two_order_mode = 'heading',","        slack_weight   = [1e3, 1e3],\n        two_order_mode = 'heading',")
    s=replace(s,'    # build Trainer','''    if weights is not None:
        mpc.load_state_dict(weights)
    # build Trainer''')
    s=replace(s,'        N = 500,','        N = horizon,')
    s=replace(s,'        num_epoch = 200,','        num_epoch = epochs,')
    s=replace(s,'        lr = 5e-4,',"""        lr = learning_rate,
        train_log_path = str(run / 'train.txt'),
        tensorboard_log_path = str(run / 'events'),
        checkpoint_path = str(run / 'ckpt'),""")
    if 'aref: float' in (Path('live')/'trainer.py').read_text():
        s=replace(s,'        gamma = 0.2,','        aref = 2.5,\n        gamma = 0.2,')
    return s

def trainer(s):
    s=s.replace('Nv = valid_ts.shape[0]', 'Nv = int(valid_ts.sum())')
    s=s.replace('_np2ts(prefs, psirefs, nlefts, nrights, poses','_np2ts(prefs, psirefs, nlefts, nrights, vrefs, poses')
    if 'mask_ls.append(' not in s:
        s=s.replace('                episode_lens[ids] += 1','                mask_ls.append(masks)\n                episode_lens[ids] += 1')
    if 'def _step_risk(' not in s:
        source=Path("drive/trainer.py").read_text()
        methods=source[source.index("    def _step_risk("):source.index("    @property",source.index("    def _step_risk("))]
        s=s.replace('    def _np2ts(',methods+'    def _np2ts(')
    s=s.replace('        if os.path.exists(self._ckpt_path): shutil.rmtree(self._ckpt_path)\n        os.mkdir(self._ckpt_path)','        os.makedirs(self._ckpt_path, exist_ok=False)')
    s=s.replace('        if os.path.exists(tensorboard_log_path):\n            shutil.rmtree(tensorboard_log_path)','        os.makedirs(tensorboard_log_path, exist_ok=False)')
    s=replace(s,'            valid_ts = torch.concat(valid_ls)',"""            valid_ts = torch.concat(valid_ls)
            if not valid_ts.any():
                raise RuntimeError('No converged steps in this rollout')""")
    s=replace(s,'            loss_policy.backward()','''            loss_policy.backward()
            for param in self._mpc.parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    raise FloatingPointError('Non-finite gradient')''')
    s=replace(s,"        self.save_ckpt(epoch, optimizer, outcomes[epoch], lsply, path=f'latest.pt')","        # The last rollout was measured before the update. Evaluate these new weights separately.\n        self.save_ckpt(epoch, optimizer, None, None, path='latest.pt')")
    s=replace(s,'            if lsply < loss_bst:',"""            print('Pre-update', outcomes[epoch], 'valid steps', int(valid_ts.sum()), 'of', valid_ts.numel())
            self.save_ckpt(epoch, optimizer, outcomes[epoch], lsply, path=f'rollout_{epoch}.pt')
            if lsply < loss_bst:""")
    return s
for name,modify in [('main.py',main),('trainer.py',trainer)]:
    path=rel/name
    src=(Path('live')/name).read_text()
    new=modify(src)
    diff.extend(difflib.unified_diff(src.splitlines(True),new.splitlines(True),'a/'+str(path),'b/'+str(path)))
    import re
    new=new.replace('from diffmpc_cbf','from diffmpc_cbf_cp')
    for mod in ['env','system','trainer']:new=new.replace(f'from {mod} import',f'from .{mod} import')
    (Path('mle')/name).write_text(re.sub(r'(?m)^sys.path.append.*\n','',new))
Path('aligned.patch').write_text(''.join(diff))
