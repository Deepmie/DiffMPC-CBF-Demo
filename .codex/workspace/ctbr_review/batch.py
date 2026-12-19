from pathlib import Path
p=Path('metadrive_parallel/experiments/ct_br/replay.py')
s=p.read_text().replace('bsz: int = 1','bsz: int = 5').replace('get_config(10, 201','get_config(5, 201').replace('env.reset_async([env_seed])','seeds=list(range(201,206))\n    live=set(range(bsz))\n    env.reset_async(seeds)').replace('env.step_async(actions)','ids0=sorted(live)\n        env.step_async(actions[ids0],ids0)')
a=s.index('        row=dict(')
b=s.index('    rows.close()',a)
s=s[:a]+'''        es,en,epsi=get_lateral_error(zeta_full[..., :nx],prefs,psirefs)
        obj=(_cw.view(1,-1,1)*(es.square()+en.square()+epsi.square()+(zeta_full[...,3:4]-vref).square())).mean((1,2))
        safe=h.clamp_max(0).square().sum(2).mean(1)
        for j,i in enumerate(ids):
            row=dict(t=k+1,seed=seeds[i],pred=obj[i].item(),safe=safe[i].item(),status=int(sqp_status[i]),u=u_envs[i].tolist(),
                lat=float(en[i,0,0]),speed=float(x_curr[i,3]),reward=rewards[j].item(),slack=slack[i,:,:3].max().item(),
                h=h[i,:,:3].min().item(),term=terminateds[j].item(),trunc=truncateds[j].item(),
                info={key:float(info[j][key]) for key in ('crash_vehicle','crash','out_of_road','arrive_dest','route_completion','velocity') if key in info[j]})
            rows.write(json.dumps(row)+"\\n")
            if row['term'] or row['trunc']:
                live.remove(i)
                print('DONE',seeds[i],k+1,row['info'])
                env.reset_async([seeds[i]],[i]);env.recv_step()
        rows.flush()
        if k%10==9: print(k+1,live)
        if not live: break
'''+s[b:]
p.with_name('panel.py').write_text(s)
