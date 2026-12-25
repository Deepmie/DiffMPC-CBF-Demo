"""Prepare a patch for separate output folders, optional warm start and consistent metrics."""
from pathlib import Path
import difflib
import re

base=Path('examples/metadrive-parallel/experiments/ct-br-spe')
changes=[]
for name in ['main.py','trainer.py','perf-safety.py']:
    old=(Path('../../..')/base/name).read_text()
    new=old
    if name=='main.py':
        new=new.replace('import sys','import sys\nfrom pathlib import Path\nfrom datetime import datetime',1)
        new=new.replace('def main(seed: int = 42):','def main(seed: int = 42, *, epochs: int = 200, init_from=None):')
        new=new.replace('    # build Trainer',"""    # A warm start uses weights only, with a fresh Adam optimizer.
    if init_from is not None:
        mpc.load_state_dict(torch.load(init_from, map_location='cpu', weights_only=True)['state_dict'])
    run_dir = Path('log/ct-br-spe') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f'Run directory {run_dir}')
    # build Trainer""")
        new=new.replace('num_epoch = 200,','num_epoch = epochs,').replace("tensorboard_log_path = f'./log/ct-br-spe/{EXPNAME}',","""train_log_path = run_dir / 'train.txt',
        checkpoint_path = run_dir / 'ckpt',
        tensorboard_log_path = run_dir / EXPNAME,""")
    if name=='trainer.py':
        new=new.replace('import shutil\n','')
        new=new.replace('''        if os.path.exists(self._ckpt_path): shutil.rmtree(self._ckpt_path)
        os.mkdir(self._ckpt_path)''','''        os.makedirs(self._ckpt_path, exist_ok=False)''')
        new=new.replace('''        if os.path.exists(tensorboard_log_path):
            shutil.rmtree(tensorboard_log_path)
''','')
        new=new.replace('            Nv = valid_ts.shape[0]',"""            Nv = int(valid_ts.sum().item())
            self._writer.add_scalar('train/valid_steps', Nv, epoch)
            if not Nv:
                self._write_log(f'Skipping epoch {epoch}. No converged steps.', mode='a')
                continue""")
        new=new.replace("        self.save_ckpt(epoch, optimizer, outcomes[epoch], lsply, path=f'latest.pt')","        self.save_ckpt(epoch, optimizer, path='latest.pt')")
    if name=='perf-safety.py':
        new=new.replace('import sys','import sys\nfrom datetime import datetime\nimport json',1)
        new=new.replace('def main(seed: int = 42):',"""def main(seed: int = 42, *, env_seed=203, checkpoint='./log/ct-br-spe/ckpt/epoch_199.pt'):""")
        new=new.replace("get_config(1, 203, False)","get_config(1, env_seed, False)").replace('    env_seed = 203\n','')
        new=new.replace("    eval_save_path = './log/ct-br-spe/eval/'\n    if not os.path.exists(eval_save_path): os.mkdir(eval_save_path)","""    eval_save_path = os.path.join('./log/ct-br-spe/eval', datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    os.makedirs(eval_save_path, exist_ok=False)
    print(f'Evaluation directory {eval_save_path}')
    valid_ls, mask_ls, steps = [], [], []""")
        new=new.replace("torch.load('./log/ct-br-spe/ckpt/epoch_199.pt', weights_only=True)","torch.load(checkpoint, weights_only=True, map_location='cpu')")
        new=new.replace('tqdm(range(200))','tqdm(range(500))')
        new=new.replace('        x_ls.append(zeta_full',"""        status = SQPStatus(sqp_status.item())
        valid_ls.append(status == SQPStatus.CONVERGED)
        mask_ls.append(masks)
        steps.append(dict(k=k, status=status.name, x=x_curr[0].tolist(),
                          action=actions[0].tolist(), psi=psi_curr.tolist(),
                          gamma=gamma_curr.tolist(), completion=float(info[0]['route_completion'])))
        x_ls.append(zeta_full""")
        new=new.replace('from diffmpc_cbf import ParallelDiffMPCBF, DmcfAdo','from diffmpc_cbf import ParallelDiffMPCBF, DmcfAdo, SQPStatus')
        i=new.index('    bvc = b_ts')
        j=new.index('    # generate_gif',i)
        new=new[:i]+'''    valid = torch.tensor(valid_ls, dtype=torch.bool, device=device)
    d = info[0]
    result = dict(seed=env_seed, checkpoint=str(checkpoint), slack=mpc._slack_weight,
                  length=len(steps), sqp_converged=sum(valid_ls), loss=None,
                  completion=float(d['route_completion']), crash=bool(d['crash']),
                  out=bool(d['out_of_road']), terminated=bool(terminateds.item()),
                  truncated=bool(truncateds.item()),
                  safe_arrive=bool(d['arrive_dest'] and not d['crash'] and not d['out_of_road']))
    if valid.any():
        def risk(br, margin, mask=None):
            values = torch.relu(margin - br[:, 1:]).square()
            if mask is not None:
                values = values * mask.unsqueeze(1)
            peaks = values.amax(dim=(1, 2))
            return 0.3 * peaks.mean() + 0.7 * peaks.topk(max(1, peaks.numel() // 10)).values.mean()
        vehicle = risk(b_ts[valid, :, :nobs], 0.5, torch.cat(mask_ls)[valid])
        road = risk(b_ts[valid, :, nobs:], 0.2)
        result['loss'] = (w1 * obj_sums[valid].mean() + w2 * vehicle + w3 * road).item()
    print(result)
    with open(os.path.join(eval_save_path, 'metrics.json'), 'w') as stream:
        json.dump(dict(result=result, steps=steps), stream, indent=2)
''' +new[j:]
    path=base/name
    for line in difflib.unified_diff(old.splitlines(True), new.splitlines(True),f'a/{path}',f'b/{path}'):
        changes.append(line if line.endswith('\n') else line+'\n\\ No newline at end of file\n')
    s=new.replace('from diffmpc_cbf','from diffmpc_cbf_cp')
    for mod in ['net','env','system','trainer']:
        s=s.replace(f'from {mod} import',f'from .{mod} import')
    s=re.sub(r'(?m)^sys.path.append.*\n','',s)
    if name=='perf-safety.py':
        s=s.replace("checkpoint='./log/","checkpoint='../../../log/")
    (Path('drive')/name).write_text(s)
Path('readiness.patch').write_text(''.join(changes))
