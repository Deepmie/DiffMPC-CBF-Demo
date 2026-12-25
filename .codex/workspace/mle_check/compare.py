import os, time, torch
from pathlib import Path
from run import Probe,app
import json
from mle.trainer import SQPStatus
class Compare(Probe):
    def __init__(self,**kw):
        super().__init__(**kw)
        self.folder=Path(self._ckpt_path).parent
        pen=float(os.getenv('SLACK','1000'))
        self._mpc._slack_weight=[pen,pen]
        start=os.getenv('START')
        if start:
            self._mpc.load_state_dict(torch.load(start,weights_only=True,map_location='cuda:0')['state_dict'])
            self.prev={k:v.clone() for k,v in self._mpc.state_dict().items()}
        print('slack',pen,'start',start)
        self.epoch=-1
        reset=self._env.reset_async
        def on_reset(*args):
            self.epoch+=1
            self.stats={}
            self.k=0
            return reset(*args)
        self._env.reset_async=on_reset
        original=self._mpc.forward
        def execute(*args,**kwargs):
            z,status=original(*args,**kwargs)
            self.valid=(status==SQPStatus.CONVERGED.value).tolist()
            return z,status
        self._mpc.forward=execute
        recv=self._env.recv_step
        def collect(*args):
            data=recv(*args)
            if args:return data
            for i,d,v in zip(data[0],data[-1],self.valid):
                r=self.stats.setdefault(int(i)+self._train_start_seed,dict(steps=0,ok=0))
                r.update(steps=r['steps']+1,ok=r['ok']+v,completion=float(d['route_completion']),out=bool(d['out_of_road']),crash=bool(d['crash']),arrive=bool(d['arrive_dest']))
            self.k+=1
            if len(data[0])==(data[3]|data[4]).sum():
                (self.folder/f'outcomes_{self.epoch}.json').write_text(json.dumps(self.stats,indent=2))
                print('epoch',self.epoch,self.stats)
            return data
        self._env.recv_step=collect
        self.counter=0
    def _get_risk_loss(self,risk_step,valid,**kwargs):
        name=['veh','road'][self.counter%2]
        self.counter+=1
        seqs=[]
        for i,(r,v) in enumerate(zip(risk_step.T,valid.T)):
            values=r[v]
            k=max(1,(len(values)+9)//10)
            if len(values):
                seqs.append(dict(seed=self._train_start_seed+i,valid=len(values),positive=int((values>0).sum()),risk=float((.3*values.mean()+.7*values.topk(k).values.mean()).detach())))
        (self.folder/f'{name}_{self.epoch}.json').write_text(json.dumps(seqs,indent=2))
        return super()._get_risk_loss(risk_step,valid,**kwargs)
if __name__=='__main__':
    app.Trainer=Compare
    app.main()
