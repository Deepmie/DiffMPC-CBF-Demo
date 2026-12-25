import os, time, torch
from pathlib import Path
import mle.main as app
class Probe(app.Trainer):
    def __init__(self,**kw):
        kw.update(N=int(os.getenv('N','500')),num_epoch=int(os.getenv('EPOCHS','1')))
        super().__init__(**kw)
        self.prev={k:v.clone() for k,v in self._mpc.state_dict().items()}
        self.step=0
        old=self._env.recv_step
        def report(*args):
            result=old(*args)
            if self.step%20==0:print(time.strftime('%H:%M:%S'),self.step,'active',result[0], 'gpu mem (MB)',round(torch.cuda.memory_allocated()/1e6))
            self.step+=1
            return result
        self._env.recv_step=report
    def train(self):
        super().train()
        print(Path(self._train_log_path).read_text())
        load=lambda name:torch.load(Path(self._ckpt_path)/name,map_location='cuda:0',weights_only=True)
        a,b=load('best_rollout.pt'),load('latest.pt')
        if self._num_epoch==1:assert all(torch.equal(a['state_dict'][k],v) for k,v in self.prev.items())
        assert b['metrics'] is None and all(torch.isfinite(t).all() for t in b['state_dict'].values())
        assert all(torch.equal(b['state_dict'][k],v) for k,v in self.prev.items() if k.startswith('_dynamic.'))
        for name,mod in [('cost',self._mpc._cost),('vehicle',self._mpc._barrier.vhgm_net),('road',self._mpc._barrier.rdgm_net)]:
            g=torch.cat([p.grad.flatten() for p in mod.parameters() if p.grad is not None])
            print(name,'gradient norm',g.norm().item())
        delta=max((b['state_dict'][k]-v).abs().max().item() for k,v in self.prev.items())
        print('max update',delta)
        assert delta>0
if __name__=='__main__':
    app.Trainer=Probe
    app.main()
