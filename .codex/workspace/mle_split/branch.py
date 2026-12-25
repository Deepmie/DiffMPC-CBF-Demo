import numpy as np
import sys, json, time
from collections import defaultdict
from mle.env import ParallelEnv,get_config
def run(mode):
    import torch
    import probe as pr
    dev='cuda:0'
    B=10
    seeds=list(range(201,211))
    starts=np.array([71,59,119,76,216,66,116,68,64,64])
    steps=12
    starts_idx=np.array([np.flatnonzero((pr.d['seed']==s)&(pr.d['k']==k))[0] for s,k in zip(seeds,starts)])
    net=pr.build(B,dev)
    net.load_state_dict(pr.init if mode=='initial' else pr.read(mode+'/update5.pt'))
    net.eval()
    inp=defaultdict(list)
    for line in open('../mle10/base.jsonl'):
        r=json.loads(line)
        inp[r['seed']].append(r['act'])
    env=ParallelEnv(B,get_config(B,201,False),2,15,.1,10.,3,2.5,seeds)
    try:
        env.reset_async()
        ids,*_=env.recv_step(B)
        for k in range(max(starts)):
            ids=np.flatnonzero(starts>k)
            env.step_async(np.array([inp[201+i][k] for i in ids]),ids)
            ids,_,_,td,tr,_=env.recv_step()
            assert not (td|tr).any()
        ids=np.arange(B)
        net._zeta_cache.copy_(torch.as_tensor(pr.d['previous'][starts_idx],device=dev))
        with torch.no_grad(),open('branch_'+mode+'.jsonl','w') as f:
            for j in range(steps):
                env.get_ego_state_async(ids)
                states=env.recv_egostate()
                if j==0:np.testing.assert_allclose(states,pr.d['x'][starts_idx],rtol=0,atol=1e-5)
                env.get_transitor_data_async(ids)
                data=env.recv_transitor()
                if j==0:
                    for key,v in zip(['pref','psiref','nleft','nright','vref','pvc','psivc','lenvc','widvc','maskvc'],data):
                        np.testing.assert_allclose(v,pr.d[key][starts_idx],rtol=0,atol=1e-5)
                t={k:torch.as_tensor(v,dtype=torch.float64,device=dev) for k,v in zip(['pref','psiref','nleft','nright','vref','pvc','psivc','lenvc','widvc','maskvc'],data)}
                pm=pr.SystemParams({'cost':{k:(t[k],0) for k in ['pref','psiref','vref']},'barrier':{k:(t[k],0) for k in ['pref','psiref','nleft','nright','pvc','psivc','lenvc','widvc','maskvc']}})
                z,status=net(torch.as_tensor(states,dtype=torch.float64,device=dev),pm,env_ids=ids)
                env.ctrl2act_async(z[:,4:6],ids)
                act=env.recv_ctrl2act()
                env.step_async(act,ids)
                ret,_,_,td,tr,infos=env.recv_step()
                assert np.array_equal(ret,ids)
                env.get_ego_state_async(ids)
                actual=env.recv_egostate()
                z=torch.nn.functional.pad(z,(0,16*16-net._vardim)).view(-1,16,16)
                b=net._barrier(z[...,:4],net.tcon(pm['barrier'],'full'))
                ms=pr.measure(z,b,t).cpu().numpy()
                y=z[...,:4].clone()
                y[:,1]=torch.as_tensor(actual,device=dev,dtype=y.dtype)
                ba=net._barrier(y,net.tcon(pm['barrier'],'full'))[:,1].cpu().numpy()
                for i,key in enumerate(ids):
                    info=infos[i]
                    row=dict(seed=201+int(key),start=int(starts[key]),j=j,st=pr.SQPStatus(int(status[i])).name,track=float(ms[i,0]),hroad=float(ms[i,1]),hveh=float(ms[i,2]),act=act[i].tolist(),v=float(actual[i,3]),out=bool(info['out_of_road']),crash=bool(info['crash']),completion=float(info['route_completion']),actual_rd=float(ba[i,3:].min()),actual_vh=float(ba[i,:3].min()))
                    f.write(json.dumps(row)+'\n')
                f.flush()
                ids=ids[~(td|tr).flatten()]
                print(time.strftime('%T'),j,'remaining',ids)
                if len(ids)==0:break
    finally:env.close()
if __name__=='__main__':run(sys.argv[1])
