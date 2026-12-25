from analysis import *
import torch
from mle.env.transitor import EnvTransitor
from mle.env import get_config
from metadrive import MetaDriveEnv
from mle.system import MetaDriveBarrier,MetaDriveCost,MetaDriveDynamic
from diffmpc_cbf_cp import DmcfAdap,SystemParams,SQPStatus
from math import pi
def controller():
    dev=torch.device('cuda:0')
    dt=torch.float64
    cost=MetaDriveCost(4,2,5,15,10.,dev,dt)
    dyn=MetaDriveDynamic(4,2,15,2.46894,1.4166,.1,.55,.001,dev,dt)
    bar=MetaDriveBarrier(4,2,5,15,2,4.515,1.852,.001,.1,.15,dev,dt)
    bounds=[torch.tensor(v,device=dev,dtype=dt) for v in [[-5,-40*pi/180],[2.8,40*pi/180]]]
    m=DmcfAdap(4,2,5,15,2,2,cost,dyn,bar,*bounds,slack_weight=[1e3,1e3],two_order_mode='heading',device=dev,dtype=dt)
    m.load_state_dict(torch.load('../../../log/ct-br-spe/ckpt/epoch_199.pt',weights_only=True,map_location='cpu')['state_dict'])
    return m
def replay(m,seq,speed,rows):
    seed=seq[0]['seed']
    env=MetaDriveEnv(get_config(10,201,False))
    try:
        env.reset(seed=seed)
        tr=EnvTransitor(env,15,.1,speed,3,2.5)
        tr.init_object()
        arrays=[np.zeros(sh,np.float32) for sh in [(16,2),(16,1),(16,1),(16,1),(16,1),(16,3,2),(16,3,1),3,3,3]]
        for k,r in enumerate(seq):
            zero=np.add(r['left'],r['right']).ravel()==0
            if zero.any():
                tr._path_planning(*arrays[:5])
                tr._predict_traffic_info(*arrays[5:],np.empty(3,dtype='<U80'))
                for t,orig in zip(arrays[:5],['pref','psi','left','right','vr']):
                    np.testing.assert_allclose(t.ravel(),np.ravel(r[orig]),atol=1e-5)
                lane=tr._route_lanes(env.agent)[-1]
                point=lane.position(lane.length-.01,0.)
                heading=lane.heading_theta_at(lane.length-.01)
                new=tr._clearance(point,heading,tr._carriageway(lane))
                pref,psi,l,h,v,p,y,length,width,mask=[m._tensor(np.stack([a,a])) for a in arrays]
                l[1,zero,0]=new[0];h[1,zero,0]=new[1]
                refs=dict(pref=(pref,0),psiref=(psi,0))
                params=SystemParams(dict(cost=dict(**refs,vref=(v,0)),barrier=dict(**refs,nleft=(l,0),nright=(h,0),pvc=(p,0),psivc=(y,0),lenvc=(length,0),widvc=(width,0),maskvc=(mask,0))))
                m.reset()
                m._zeta_cache[:]=m._tensor(seq[k-1]['z'])
                z,st=m.forward(m._tensor([r['x'],r['x']]),params)
                row=dict(seed=seed,speed=speed,k=k,nzero=int(zero.sum()),logged=r['st'],before=SQPStatus(int(st[0])).name,after=SQPStatus(int(st[1])).name,left=new[0],right=new[1])
                print(row,flush=True)
                rows.append(row)
            env.step(np.array(r['act'],np.float32))
    finally:env.close()
if __name__=='__main__':
    with torch.no_grad():
        m=controller()
        rows=[]
        for tag,speed,seeds in [('base',10.,[209,210]),('slow',8.,[201,208,209,210])]:
            data=read(tag)
            for seed in seeds:
                replay(m,data[seed],speed,rows);write('endpoint',rows)
