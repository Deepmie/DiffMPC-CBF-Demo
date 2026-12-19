from pathlib import Path
p=Path('metadrive_parallel/experiments/ct_br/perf.py')
s=p.read_text().replace('def main(seed:', '@torch.no_grad()\ndef main(seed:').replace('    env_seed = 203','    env_seed = int(os.getenv("SEED",203))').replace('    mpc.load_state_dict(ckpt[\'state_dict\'])', '''    initial=deepcopy(mpc.state_dict())
    if not os.getenv("INIT"):
        mpc.load_state_dict(ckpt['state_dict'])
    for key,v in mpc.state_dict().items():
        print("delta", key,(v-initial[key]).norm().item())
    mpc.eval()
    import json
    rows=open(os.getenv("OUT","trace")+".jsonl","w")
    if os.getenv("WEIGHT"):
        mpc._slack_weight=[float(os.getenv("WEIGHT"))]*2
    if os.getenv("MARGIN"):
        barrier._L+=float(os.getenv("MARGIN"))*2
        barrier._W+=float(os.getenv("MARGIN"))*2
    if os.getenv("NO"):
        barrier._no=True
    original=barrier._get_gamma
    def gamma(*args):
        val=original(*args)
        if os.getenv("GAMMA"): val[:,:,:3]=float(os.getenv("GAMMA"))
        mpc.g=val
        return val
    barrier._get_gamma=gamma''').replace('    for k in range(200):','    for k in range(int(os.getenv("LIMIT",200))):').replace('        pctn = {','        if os.getenv("NO"): masks.zero_()\n        pctn = {')
a=s.index('        env.render(')
b=s.index('        if (terminateds',a)
s=s[:a]+'''        h=b_ls[-1]
        raw=bmv(mpc._brwt,h.mT).mT
        slack=zeta_full[:,:mpc._Tm,ntau:]
        row=dict(t=k+1,state=x_curr[0],u=u_envs[0],act=actions[0].tolist(),nxt=ego_states[0].tolist(),
                 plan=zeta_full[0,:,:nx],status=int(sqp_status.item()),mask=masks[0],ob=poses[0],oyaw=headings[0],
                 length=lengths[0],width=widths[0],ref=prefs[0],yaw=psirefs[0],h=h[0],cbf=raw[0],
                 slack=slack[0],gamma=mpc.g[0],reward=rewards.item(),term=terminateds.item(),trunc=truncateds.item(),
                 info={key:float(info[0][key]) for key in ('crash_vehicle','crash','out_of_road','arrive_dest','route_completion','velocity') if key in info[0]})
        rows.write(json.dumps(row,default=lambda x:x.tolist())+"\\n")
        rows.flush()
        if k%10==9 or (terminateds | truncateds).item(): print(k+1,sqp_status.tolist(),row["info"])
'''+s[b:]
s=s.replace("    generate_gif(frames, os.path.join(eval_save_path, 'demo.gif'))","    rows.close()\n    env.close()")
p.with_name('replay.py').write_text(s)
