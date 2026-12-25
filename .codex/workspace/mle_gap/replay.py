from pathlib import Path
import json,sys,os,numpy as np
from metadrive import MetaDriveEnv
from mle.env.config import get_config
def state(v):
    return np.asarray([*v.position,v.heading_theta,v.speed,*v.velocity,v.body.getAngularVelocity()[2],v.steering],float)
def act(v,u):
    a,d=np.array(u,dtype=np.float32)
    th=v.MASS*a/(4*v.config['max_engine_force']) if a>=0 else v.MASS*a*.02/(4*v.config['max_brake_force'])
    return np.clip([d/np.deg2rad(float(v.max_steering)),th],-1.,1.).astype(np.float32)
def replay(seed,tag,branch):
    seq=[r for r in map(json.loads,open(f'../mle10/{tag}.jsonl')) if r['seed']==seed]
    env=MetaDriveEnv(get_config(10,201,False))
    try:
        env.reset(seed=seed)
        v=env.agent
        print('settings',v.MASS,v.config['max_engine_force'],v.config['max_brake_force'],v.enable_reverse,v.max_steering,env.config['physics_world_step_size'],env.config['decision_repeat'])
        before=[];after=[]
        for r in seq:
            a=np.asarray(r['act'],np.float32)
            np.testing.assert_allclose(act(v,r['z'][0][4:6]),a,atol=1e-6,rtol=0)
            before.append(state(v))
            obs,rew,term,trunc,info=env.step(a)
            after.append(state(v))
        np.testing.assert_allclose(np.asarray(before)[:,:4],[r['x'] for r in seq],atol=1e-5,rtol=0)
        np.testing.assert_allclose(np.asarray(after)[:,:4],[r['actual'] for r in seq],atol=1e-5,rtol=0)
        np.savez(f'data/{tag}{seed}.npz',before=before,after=after)
        print('replayed',seed,len(seq))
        if not branch:return
        valid=np.array([r['k'] for r in seq if r['st']=='CONVERGED' and (np.asarray(r['left'])+np.asarray(r['right'])).min()>.1])
        rng=np.random.default_rng(seed)
        # Stratified in time, plus targeted states around each route end.
        uniform=np.array([rng.choice(block) for block in np.array_split(valid,20)])
        ends=valid[-15::3]
        choice=np.r_[uniform,np.setdiff1d(valid,uniform)]
        out=[]
        Path(f"data/open{seed}.jsonl").write_text("")
        for k in choice:
            k=int(k)
            env.reset(seed=seed)
            for j in range(k):
                env.step(np.array(seq[j]['act'],np.float32))
            v=env.agent
            if np.max(np.abs(state(v)-before[k]))>1.e-4:
                env.close()
                env=MetaDriveEnv(get_config(10,201,False))
                env.reset(seed=seed)
                for j in range(k):
                    env.step(np.array(seq[j]['act'],np.float32))
                v=env.agent
            err0=float(np.max(np.abs(state(v)-before[k])))
            assert err0 < 1.e-4,err0
            q=seq[k]
            executed=[]
            for j in range(15):
                obs,rew,term,trunc,info=env.step(act(v,q['z'][j][4:6]))
                executed.append(state(v).tolist())
                if term or trunc:break
            err1=float(np.max(np.abs(np.array(executed[0])-after[k])))
            assert err1<.002,err1
            out.append(dict(seed=seed,k=k,e0=err0,e1=err1,uniform=bool(k in uniform),states=executed,out=bool(info['out_of_road']),crash=bool(info['crash']),arrive=bool(info['arrive_dest'])))
            with open(f'data/open{seed}.jsonl','a') as f:f.write(json.dumps(out[-1])+'\n')
            print('branch',seed,k,len(executed))
    finally:env.close()
if __name__=='__main__':
    seed=int(sys.argv[1])
    replay(seed,'slow',False)
    replay(seed,'base',True)
