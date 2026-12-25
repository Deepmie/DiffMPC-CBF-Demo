from dy.predy.collect import *
from dy.predy.mpc_sampler import Sampler
from dy.system import MetaDriveDynamic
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
 print('state',x)
 for base in (1,0,2):
    if base==2:
        from dy.predy.offline import make_dynamic
        learned=make_dynamic('cuda:0')
        learned.load_state_dict(torch.load('fit/dynamic_best.pt',weights_only=True)['dynamic'])
        m.mpc._dynamic=learned.requires_grad_(False)
    elif base==1:
        bicycle=m.mpc._dynamic
        m.mpc._dynamic=MetaDriveDynamic(7,2,15,2.46894,1.4166,.1,.55,.001,torch.device('cuda'),torch.float64)
    else:m.mpc._dynamic=bicycle
    m.reset(env)
    u,code=m.act(x)
    print(['fixed','base','learned'][base],code,u,flush=True)
finally:env.close()
