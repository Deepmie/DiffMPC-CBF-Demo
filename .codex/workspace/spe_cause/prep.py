from pathlib import Path
s=Path('../spe_p0/prepare.py').read_text().split("d=Path('metadrive_parallel/experiments/ct_br_spe')")[0]
exec(s)
for name in ['safe_arrive','epoch_99','ckpt_bst','latest']:
 shutil.copyfile(root/ck.with_name(name+'.pt'),name+'.pt')
w.write_text(w.read_text().replace('info.update(before=before','info.update(ego_size=[float(env.agent.LENGTH),float(env.agent.WIDTH)],yellow=bool(env.agent.on_yellow_continuous_line),before=before'))
d=Path('metadrive_parallel/experiments/ct_br_spe')
p=d/'trainer.py'
s=p.read_text().replace('        for epoch in range(self._num_epoch):','''        from audit import record, gradients
        case=torch.load('safe_arrive.pt',weights_only=True)
        self._mpc.load_state_dict(case['state_dict'])
        optimizer.load_state_dict(case['optimizer'])
        for epoch in range(1):''').replace("                for sts in sqp_status",'''                record('base',k,self._mpc,0,self._env,x_curr,zeta_full,b_ls[-1],info[0],prefs,psirefs,poses,headings,sqp_status,actions[0])
                for sts in sqp_status''')
s=s[:s.index('            # save best weight')]+'''            print('TRAIN',outcomes,loss_policy.item(),flush=True)
            gradients(self._mpc, optimizer, loss_policy, [w1*obj_sums[valid].mean(),w2*loss_vc[valid].sum(-1).mean(),w3*loss_rd[valid].sum(-1).mean()],case)
            return

'''+s[s.index('    def eval('):]
p.write_text(s)
p=Path('diffmpc_cbf_cp/dmcf_ado.py')
p.write_text(p.read_text().replace('        self._first_forward = False','        self.iterations = i\n        self._first_forward = False'))
