from replay import state,act,MetaDriveEnv,get_config,np,sys
from mle.env.transitor import EnvTransitor
def run(seed):
    config=get_config(10,211,False)
    config["traffic_density"]=0.0
    env=MetaDriveEnv(config)
    rng=np.random.default_rng(17*seed)
    try:
        tests=[]
        for i in range(12):
            env.reset(seed=seed)
            v=env.agent
            tr=EnvTransitor(env,15,.1,10.,3,2.5)
            tr.init_object()
            heading=0.
            start=int(rng.integers(24,38))
            for k in range(start):
                _,_,tm,tc,info=env.step(act(v,[2.65,heading]))
                assert not (tm or tc),(i,k,info)
            ref,psi,left,right,vr=tr._path_planning(np.zeros((16,2)),*[np.zeros((16,1)) for _ in range(4)])
            ref=np.c_[ref,psi,left,right]
            x=state(v)
            accel=np.interp(np.arange(15),[0,4,9,14],rng.uniform(-5,2.8,4))
            steer=np.interp(np.arange(15),[0,4,9,14],rng.uniform(-.65,.65,4))
            u=np.stack([accel,steer],-1)
            seq=np.full((15,4),np.nan)
            for j,c in enumerate(u):
                _,_,tm,tc,info=env.step(act(v,c))
                seq[j]=state(v)[:4]
                if tm or tc:break
            tests.append([x,u,ref[1:],seq,info['out_of_road'],info['crash']])
        np.savez(f'data/stress{seed}.npz',**dict(zip(['x','u','r','y','out','crash'],map(np.stack,zip(*tests)))))
        print('done',seed)
    finally:env.close()
if __name__=='__main__':run(int(sys.argv[1]))
