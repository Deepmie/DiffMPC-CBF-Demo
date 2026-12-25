from pathlib import Path
p=Path('mle/env/worker.py')
s=p.read_text()
if 'info.update(actual' not in s:
 s=s.replace("                buffers['_obses'][rank] = obs\n                buffers['_rewards'][rank] = reward\n","""                ego = env.agent
                info.update(actual=[*map(float,ego.position),float(ego.heading_theta),float(ego.speed)],yellow=bool(ego.on_yellow_continuous_line),white=bool(ego.on_white_continuous_line),sidewalk=bool(ego.crash_sidewalk),onlane=bool(ego.on_lane),lane=str(ego.lane.index))
                buffers['_obses'][rank] = obs
                buffers['_rewards'][rank] = reward
""")
 p.write_text(s)
s=Path("mle/perf-mle.py").read_text()
s='import json\n'+s
s=s[:s.index('    eval_save_path =')] + '''    tag = os.getenv('TAG','base')
    output=open(tag+'.jsonl','w',buffering=1)
    mpc._dynamic.requires_grad_(False)
''' + s[s.index("    ckpt = torch.load('./log/ct-br-spe/ckpt/epoch_199"):]
s=s.replace("torch.load('./log/ct-br-spe/ckpt/epoch_199.pt',","torch.load('../../../log/ct-br-spe/ckpt/epoch_199.pt',")
s=s.replace('for k in tqdm(range(N)):',"for k in range(int(os.getenv('LIMIT',N))):")
s=s[:s.index('        env.render(')]+s[s.index('        # interaction with parallel env'):]
s=s.replace('        valid_ls.append(valid)', '''        assert list(ids)==list(undone_ids)
        for j,(i,d) in enumerate(zip(ids,info)):
            row=dict(seed=seeds[i],k=k,st=SQPStatus(int(sqp_status[j])).name,x=x_curr[j].tolist(),z=zeta_full[j].tolist(),act=actions[j].tolist(),pref=prefs[j].tolist(),psi=psirefs[j,:,0].tolist(),vr=vrefs[j,:,0].tolist(),left=nlefts[j].tolist(),right=nrights[j].tolist(),b=br[j].tolist(),g=gamma[j].tolist(),psi_curr=psi_curr[j].tolist(),completion=float(d['route_completion']),term=bool(terminateds[j]),trunc=bool(truncateds[j]),**{key:bool(d[key]) for key in ['arrive_dest','crash','crash_vehicle','out_of_road','yellow','white','sidewalk','onlane']},actual=d['actual'],lane=d['lane'])
            print(json.dumps(row),file=output)
            if row['term'] or row['trunc']:print('end',seeds[i],k+1,row['completion'],row['st'],row['arrive_dest'],row['out_of_road'],row['yellow'],row['white'],flush=True)
        if k%10==0:print('step',k,flush=True)
        valid_ls.append(valid)''')
s=s[:s.index('    for seed, frame in zip')]+'''    print('policy',float(loss_policy),'track',float(obj_sums[valid].mean()),'veh',float(loss_vc[valid].sum(-1).mean()),'road',float(loss_rd[valid].sum(-1).mean()))
    output.close()
    env.close()
    loss_policy.backward()
    for m in (mpc._cost,mpc._barrier.vhgm_net,mpc._barrier.rdgm_net):
        g=torch.cat([p.grad.flatten() for p in m.parameters()])
        print('grad',float(g.norm()),torch.isfinite(g).all().item())
if __name__=='__main__':main()
'''
Path('mle/trace.py').write_text(s)
