from pathlib import Path
w=Path('metadrive_parallel/env/worker.py')
s=w.read_text().replace('        transitor = EnvTransitor(env, T, delta_t, vref, nobs)','''        transitor = EnvTransitor(env, T, delta_t, vref, nobs)
        import os,json
        hist=os.getenv("HISTORY","0").split(',')
        count=int(hist[rank%len(hist)])
        if count:
            control=[np.array(json.loads(line)['act'],dtype=np.float32) for line in open("base.jsonl")]
            for episode in range(count):
                env.reset(seed=203)
                for u in control:
                    _,_,term,trunc,_=env.step(u)
                    if term or trunc:break''').replace('                buffers[\'_obses\'][rank] = obs\n                buffers[\'_rewards\'][rank] = 0.0','''                offsets=os.getenv("OFFSET","0").split(',')
                offset=float(offsets[rank%len(offsets)])
                if offset:env.agent.set_position(env.agent.position + np.array([0.,offset]))
                buffers['_obses'][rank] = obs
                buffers['_rewards'][rank] = 0.0''')
w.write_text(s)
p=Path('sweep.py')
s=p.read_text().replace("def weights(name):","def weights(name):\n name=name.split('__')[-1]").replace('    group(env,names)','    group(env,names)')
p.write_text(s)
