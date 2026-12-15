from metadrive_parallel import main
class Test(main.Trainer):
 def train(self):
    self._N=6
    self._mpc._two_order_mode=self._mpc_eval._two_order_mode='heading'
    self._envseed_test=[201]
    self._eval_nums=44
    super().train()
    print(self.eval())
    assert self._mpc._dynamic.training
if __name__=='__main__':
 main.Trainer=Test
 main.main()
