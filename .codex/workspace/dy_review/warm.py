from dy.predy.collect import *
from dy.predy.mpc_sampler import Sampler
from dy.predy.offline import make_dynamic
import torch
env=MetaDriveEnv(get_config(10,201,False))
try:
 env.reset(seed=206)
 m=Sampler('cuda')
 car=env.agent
 factors=limits(car,.02)
 for k in range(40):
    action=to_action([2.5,-.11 if k>35 else 0],factors)
    _,_,tm,tc,info=env.step(action)
    assert not (tm or tc)
 x=state(car)
 m.reset(env)
 u,code=m.act(x)
 assert code==1
 saved=m.mpc._zeta_cache.clone()
 print('bicycle',u)
 learned=make_dynamic('cuda:0')
 learned.load_state_dict(torch.load('fit/dynamic_best.pt',weights_only=True)['dynamic'])
 m.mpc._dynamic=learned.requires_grad_(False)
 m.reset(env)
 m.mpc._zeta_cache[:,1:15,7:9]=saved[:,:14,7:9]
 m.mpc._zeta_cache[:,14,7:9]=saved[:,13,7:9]
 u,code=m.act(x)
 print('learned warm start',u, code)
finally:env.close()
