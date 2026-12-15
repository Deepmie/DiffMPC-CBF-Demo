"""Swap one part of the trained model at a time. Keep the same environment, solver and random seed."""
import torch, numpy as np
from copy import deepcopy
from metadrive_parallel import main
from metadrive_parallel.env.transitor import EnvTransitor

predict=EnvTransitor._predict_traffic_info
def trace(self,*args):
    real=self._env.engine.traffic_manager.traffic_vehicles
    count=(len(self._traffic),len(real))
    if count!=getattr(self,"last_count",None):
        print("traffic", self._env.current_seed, "stored/live", count)
        self.last_count=count
    return predict(self,*args)
EnvTransitor._predict_traffic_info=trace

class Compare(main.Trainer):
    def train(self):
        self.train_seeds = [102,179,92,14]
        initial=deepcopy(self._mpc_eval.state_dict())
        final=torch.load('step29.pt',map_location=self._device,weights_only=True)
        for key in final:print("CHANGE",key,(final[key]-initial[key]).norm().item())
        for self.stage in ("dynamic","policy"):
            state={k:final[k] if k.startswith('_dynamic')==(self.stage=='dynamic') else initial[k] for k in final}
            self._mpc_eval.load_state_dict(state)
            print(self.stage,self.eval())
if __name__=='__main__':
    main.Trainer=Compare
    main.main()
