import mle.main as main
import inspect
import torch
from mle.trainer import Trainer
main.ParallelEnv=lambda **kw:None
try:
    main.main()
except TypeError as exc:
    print(exc)
device='cuda:0'
for f in [
    lambda: main.np.array([1,3])[torch.tensor([True,False],device=device)],
    lambda: torch.zeros(10,16,1,device=device).__setitem__(slice(None),torch.ones(10,3,device=device)),
    lambda: torch.zeros(10,device=device,dtype=torch.int32).mean(),
    lambda: Trainer._get_risk_loss(None,torch.zeros(500,10),beta=.7,topk=.1),
]:
    try: f()
    except Exception as exc: print(type(exc).__name__,exc)
