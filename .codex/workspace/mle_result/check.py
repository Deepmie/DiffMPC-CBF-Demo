"""Replay real variable-length trajectories through train(), replacing the simulator + QP only."""
import torch,numpy as np,sys,json,shutil,tempfile
from pathlib import Path
from mle.diagnostic_trainer import Trainer, SQPStatus
sys.path.insert(0,'../mle10')
from analysis import read
rows=read('../mle10/base')
torch.set_default_dtype(torch.float64)
class Env:
    def reset_async(self):
        self.k=-1
        self.ids=np.arange(10)
        self.batches=[]
    def recv_step(self,*args):
        info=[]
        for i in self.ids:
            r=rows[201+i][max(0,self.k)]
            info.append(dict(arrive_dest=r['arrive_dest'],out_of_road=r['out_of_road'],crash=r['crash'],crash_vehicle=r['crash_vehicle'],route_completion=r['completion']))
        return self.ids,None,None,np.array([self.k+1==len(rows[201+i]) for i in self.ids]),np.zeros(len(self.ids),bool),info
    def get_transitor_data_async(self,ids):
        self.k+=1
        if ids is not None:self.ids=ids
        self.batches.append(tuple(self.ids))
        self.batch=[rows[201+i][self.k] for i in self.ids]
    def recv_transitor(self):
        item=lambda key:np.array([r[key] for r in self.batch])
        return item('pref'),item('psi')[...,None],item('left'),item('right'),item('vr')[...,None],item('b'),item('left'),item('right'),item('left'),np.ones((len(self.ids),3))
    def get_ego_state_async(self,ids):pass
    def recv_egostate(self):return np.stack([r['x'] for r in self.batch])
    def ctrl2act_async(self,*args):pass
    def recv_ctrl2act(self):pass
    def step_async(self,*args):pass
class Barrier(torch.nn.Module):
    def forward(self,x,params):return params[0]['pvc']
class Solver(torch.nn.Module):
    def __init__(self,env):
        super().__init__()
        self._cost=torch.nn.Linear(1,1)
        self._cost.weight.data.zero_()
        self._dynamic=torch.nn.Linear(1,1)
        self._barrier=Barrier()
        self._nx,self._nu,self._nb,self._T,self._ntau,self._nv,self._vardim=4,2,5,15,6,16,254
        self.env=env
    def _ones(self,*args):return torch.ones(*args)
    def _zeros(self,*args):return torch.zeros(*args)
    def _tensor(self,x):return torch.as_tensor(x)
    def tcon(self,params,t):return params
    def reset(self):pass
    def forward(self,x,params,env_ids):
        z=torch.tensor([r['z'] for r in self.env.batch]).flatten(1)[:,:254]
        valid=torch.tensor([r['st']=='CONVERGED' for r in self.env.batch])
        z[~valid]=1e5
        return z+self._cost.weight,torch.where(valid,1,8)
def test():
    env=Env()
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        tr=Trainer(env,Solver(env),.1,500,10,1,5e-4,[1.,.5,.5],48,24,10,2.5,.2,500,201,10,201,10,torch.float64,torch.device('cpu'),tmp+'/train.txt',tmp+'/events',tmp+'/weights')
        try:tr.train()
        finally:tr._writer.close()
        ckpt=torch.load(tr._ckpt_path+'/best_rollout.pt',weights_only=True)
        print('batch patterns',len(set(env.batches)),env.batches[-1])
        print(ckpt['metrics'],'policy',ckpt['eval_loss'])
        assert abs(ckpt['eval_loss']-.7480188)<1e-7
        assert abs(ckpt['metrics']['sqp_sr']-.94409671326)<1e-6
        assert ckpt['metrics']['safe_arrive']==.6
        assert torch.isfinite(tr._mpc._cost.weight.grad).all()
        assert tr._mpc._cost.weight.abs().item()>0.
        records=[json.loads(s) for s in Path(tr._ckpt_path+'/scenarios.jsonl').read_text().splitlines()]
        assert len(records)==10 and sum(r['safe'] for r in records)==6 and sum(r['valid'] for r in records)==1733
        assert abs(np.mean([r['road'] for r in records])-.1618305)<1e-6
        print('passed')
if __name__=='__main__':test()
