from metadrive_parallel.experiments.ct_br import main
import torch
class Check(main.Trainer):
 def train(self):
  self._N=108
  self._eval_nums=4
  self._envseed_test=[201,203]
  before={k:v.clone() for k,v in self._mpc.state_dict().items()}
  super().train()
  after=self._mpc.state_dict()
  assert all(torch.isfinite(v).all() for v in after.values())
  print('Changed parameters', [k for k in before if not torch.equal(before[k],after[k])])
  assert all(torch.equal(before[k],after[k]) for k in before if '_dynamic.' in k)
  print('Frozen dynamics verified')
if __name__=='__main__':
 main.Trainer=Check
 main.main()
