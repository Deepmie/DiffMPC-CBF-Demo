import json, numpy as np
from collections import defaultdict
from mle.env import ParallelEnv,get_config
def collect():
    rows=defaultdict(list)
    for line in open('../mle10/base.jsonl'):
        r=json.loads(line)
        rows[r['seed']].append(r)
    seeds=list(range(201,211))
    env=ParallelEnv(10,get_config(10,201,False),2,15,0.1,10.,3,2.5,seeds)
    names=['pref','psiref','nleft','nright','vref','pvc','psivc','lenvc','widvc','maskvc']
    d=defaultdict(list)
    try:
        env.reset_async()
        ids,*_=env.recv_step(10)
        for k in range(500):
            batch=[rows[201+i][k] for i in ids]
            env.get_transitor_data_async(ids)
            data=env.recv_transitor()
            env.get_ego_state_async(ids)
            x=env.recv_egostate()
            for key,item in zip(names,data):d[key].extend(item)
            for key in ['seed','k','x','st','b','z','actual']:d[key].extend([r[key] for r in batch])
            d['previous'].extend([rows[r['seed']][k-1]['z'] if k else np.zeros((16,16)) for r in batch])
            np.testing.assert_allclose(x,[r['x'] for r in batch],rtol=0,atol=1e-5)
            np.testing.assert_allclose(data[0],[r['pref'] for r in batch],rtol=0,atol=1e-5)
            env.step_async(np.array([r['act'] for r in batch]),ids)
            ids,_,_,td,tr,_=env.recv_step()
            ids=ids[~(td|tr).flatten()]
            if k%50==0: print(k,ids)
            if not len(ids):break
        np.savez_compressed('inputs.npz',**d)
        print('matched',len(d['k']))
    finally:
        env.close()
if __name__=='__main__':collect()
