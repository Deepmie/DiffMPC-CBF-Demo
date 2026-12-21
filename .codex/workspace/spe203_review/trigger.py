import json,csv,sys
import numpy as np
from drive.env import get_config
from metadrive import MetaDriveEnv
from metadrive.policy.idm_policy import IDMPolicy

def run(file,force):
    env=MetaDriveEnv(get_config(1,203,False))
    original=IDMPolicy.acceleration
    decisions=[]
    def inspect(self,front_obj,dist_to_front):
        acc=original(self,front_obj,dist_to_front)
        if self.control_object.LENGTH==5.74:
            decisions.append((k, self.control_object.speed, acc, str(front_obj is env.agent) if front_obj else '-',front_obj.LENGTH if front_obj else 0,dist_to_front, self.target_speed))
        return acc
    IDMPolicy.acceleration=inspect
    try:
        env.reset(seed=203)
        tm=env.engine.traffic_manager
        data=list(map(json.loads,open(file+'.jsonl')))
        err=0.
        for k,rec in enumerate(data):
            if force:
                if k==0:
                    waiting=tm.block_triggered_vehicles.pop()
                if k==force:
                    tm._traffic_vehicles+=list(tm.get_objects(waiting.vehicles).values())
            _,_,term,trunc,d=env.step(np.array(rec['act'],dtype=np.float32))
            err=max(err,np.linalg.norm(env.agent.position-np.array(rec['actual'][:2])))
            if term or trunc: break
        print(file,force,'max ego error',err,'end',k+1,d['arrive_dest'],d['crash'],d['out_of_road'],'first',decisions[0][0], 'k100',next(row for row in decisions if row[0]==100))
        with open(f'idm_{file}_{force}.csv','w') as out:
            w=csv.writer(out)
            w.writerow(['k','truck_speed','idm_command','front_is_ego','front_length','front_dist','target_kmh'])
            w.writerows(decisions)
    finally:
        IDMPolicy.acceleration=original
        env.close()

for f in ['late','old122']:
    for t in (0,20,21):
        run(f,t)
