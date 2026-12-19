from metadrive_parallel.experiments.ct_br import main,metrics
class Check(metrics.Trainer):
 def train(self):
    self._N=12
    self._envseed_test=[201,203]
    self._eval_nums=4
    super().train()
if __name__=="__main__":
 main.Trainer=Check
 main.main()
