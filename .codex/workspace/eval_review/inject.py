from pathlib import Path
p=Path('metadrive_parallel/trainer.py')
s=p.read_text().replace('        self._env.reset_async(seeds)','''        print("TRAIN_SEEDS", seeds)
        self.train_seeds = seeds
        self.initial = {k:v.detach().clone() for k,v in self._mpc_eval.state_dict().items()}
        self.stage = 0
        print("baseline",self.eval())
        self._env.reset_async(seeds)''').replace('                self._env.reset_async(seeds, done_ids)','                print("NEW",k,seeds)\n                self._env.reset_async(seeds, done_ids)').replace('                    lsply_el, lsdym_el = self.eval()', '''                    self.stage = update_nums
                    torch.save(self._mpc_eval.state_dict(),f"step{update_nums}.pt")
                    lsply_el, lsdym_el = self.eval()''').replace('                loss_policy_partial.backward()', '                if loss_policy_partial.requires_grad: loss_policy_partial.backward()')
s=s.replace('        _bsz: int = 1','        _bsz: int = 9\n        statuses=[]\n        live=[]\n        rewards_log=[]\n        still=np.ones(9,bool)').replace('        for seed in self._envseed_test:', '        for seed in [self.train_seeds + self._envseed_test]:').replace('reset_async([seed])','reset_async(seed)').replace('                if (terminateds | truncateds).item(): break','''                statuses.append(sqp_status.cpu().numpy())
                live.append(still.copy())
                rewards_log.append(rewards.ravel()[ids.argsort()])
                done=ids[(terminateds|truncateds).flatten()]
                if len(done):
                    print("TERMINATION",k,done, [str(i)[:200] for i in info])
                    still[done]=False
                    self._mpc_eval.reset(done)
                    self._env_eval.reset_async([seed[i] for i in done], done)
                    self._env_eval.recv_step()''')
s=s.replace('        return loss_policy.item(), loss_dynamic.item()', '''        terms=[obj_sums.mean((1,2)),safe_sums.mean((1,2)),x_deltas.square().mean(1)]
        terms += [(_cw*x.squeeze(-1).square()).mean(1) for x in (es,en,epsi,x_ts[...,3:4]-self._vref)]
        terms += [en[:,0,0],epsi[:,0,0],x_curr_ts[:,3],u_ts[:,0],u_ts[:,1]]
        data=torch.stack(terms,1).cpu().numpy().reshape(-1,9,len(terms))
        np.savez(f"stage{self.stage}.npz",data=data,seeds=seed,valid=live,status=statuses,rewards=rewards_log)
        for group in [slice(4),slice(4,None)]:
            d=data[:,group][np.array(live)[:,group]]
            print('PANEL',self.stage,group,len(d),d[:,:7].mean(0),'real',np.sqrt((d[:,7:9]**2).mean(0)),np.sqrt(((d[:,9]-10)**2).mean()),'sqp',np.mean(np.array(statuses)[:,group]==1))
        return (d[:,0]+d[:,1]).mean(),d[:,2].mean()''')
p.write_text(s)
