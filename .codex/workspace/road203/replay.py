from metadrive import MetaDriveEnv
from drive.env.config import get_config
from check import read,np
import csv
seq=read('../spe203_restart/warm')
env=MetaDriveEnv(get_config(1,203,False))
def pose(ego):return np.array([*ego.position,ego.heading_theta,ego.speed])
def run(start,steer=1,throttle=None):
 global env
 env.close()
 env=MetaDriveEnv(get_config(1,203,False))
 env.reset(seed=203)
 a=env.agent
 for i,r in enumerate(seq):
    act=np.array(r['act'],np.float32)
    if i>=start:
        act[0]=steer
        if throttle!=None:act[1]=throttle
    if i<start: np.testing.assert_allclose(pose(a),r['x'],atol=1e-5)
    _,_,term,trunc,info=env.step(act)
    if i<start:np.testing.assert_allclose(pose(a),r['actual'],atol=1e-5)
    if start==127 and i>=122:
        lane=a.lane
        print(i,pose(a),lane.index,lane.center,lane.radius,lane.width,lane.angle,lane.start_phase,lane.end_phase,'vehicle',a.LENGTH,a.WIDTH)
        res=env.engine.physics_world.static_world.contactTest(a.chassis.node(),True)
        for c in res.getContacts():
            m=c.getManifoldPoint()
            obj=c.getNode1();print(obj.getTransform(),obj.getShape(0),obj.getShape(0).getHalfExtentsWithMargin() if hasattr(obj.getShape(0),"getHalfExtentsWithMargin") else None)
            print(c.getNode0().name,c.getNode1().name,m.getDistance(),m.getPositionWorldOnA(),m.getPositionWorldOnB())
    if term or trunc:break
 d=dict(start=start,steer=steer,throttle=throttle,k=i,white=a.on_white_continuous_line,crash=info['crash'],x=a.position[0],y=a.position[1],psi=a.heading_theta,v=a.speed)
 print(d)
 return d
if __name__=='__main__':
 try:
    rows=[run(127)]
    for k in (126,125,124,123,122,121,120,119,118,117,116,115,114,113,112):
        for th in (None,-1.):
            rows.append(run(k,1,th))
    with open('replay.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
 finally:env.close()
