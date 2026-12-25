from replay import env,seq,pose,np
from panda3d.bullet import BulletRigidBodyNode
from panda3d.core import TransformState,Vec3,Point3
from geometry import separating_gap
from summarize import road
from check import psi
env.reset(seed=203)
a=env.agent
try:
 for r in seq:
    _,_,term,trunc,info=env.step(np.array(r['act'],np.float32))
    np.testing.assert_allclose(pose(a),r['actual'],atol=1e-5)
 body=a.chassis.node()
 print('pose',pose(a),'hpr',a.chassis.getHpr(),'shape shift',body.getShapeTransform(0))
 print('chassis transform',body.getTransform(),'half',body.getShape(0).getHalfExtentsWithMargin())
 world=env.engine.physics_world.static_world
 c=next(c for c in world.contactTest(body,True).getContacts() if 'SOLID_SINGLE_WHITE' in c.getNode1().name)
 line=c.getNode1()
 loc=line.getTransform()
 l=[*list(loc.getPos())[:2], np.deg2rad(loc.getHpr()[0])]
 length,width,_=np.array(line.getShape(0).getHalfExtentsWithMargin())*2
 print('line',l,length,width)
 print('contact',c.getManifoldPoint().getDistance())
 print('direct pair body', [e.getManifoldPoint().getDistance() for e in world.contactTestPair(body,line).getContacts()])
 mp=c.getManifoldPoint()
 print('local A',mp.getLocalPointA(),'vs inverse world',body.getTransform().getMat().xformPoint(mp.getLocalPointA()),'world',mp.getPositionWorldOnA())
 print('line B',line.getTransform().getMat().xformPoint(mp.getLocalPointB()),'world',mp.getPositionWorldOnB())
 print('velocity',a.velocity)
 print('h0',r['b'][0][-1],'h1',r['b'][1][-1],'g',r['g'][0][-1], 'psi1',psi(r)[0][0,-1])
 old=r['x']
 for name,s in [('current',old),('plan',r['z'][1]),('pos_only',r['actual'][:2]+r['z'][1][2:4]),('actual',r['actual'])]:
    print(name,'right h',r['b'][0][-1] if name=='current' else road(r,s,.0375)[1],'SAT planar box',separating_gap(s,l,length,width))
    dummy=BulletRigidBodyNode('test')
    dummy.addShape(body.getShape(0),body.getShapeTransform(0))
    for tilt in [True,False]:
        tf=body.getTransform()
        hpr=tf.getHpr()
        hpr[0]+=np.rad2deg(s[2]-a.heading_theta)
        if not tilt:hpr[1]=hpr[2]=0
        dummy.setTransform(TransformState.makePosHpr(Point3(float(s[0]),float(s[1]),tf.getPos()[2]),hpr))
        cs=world.contactTestPair(dummy,line)
        print('tilted',tilt,[m.getManifoldPoint().getDistance() for m in cs.getContacts()])
 local=Point3(mp.getLocalPointA())
 target=np.array(mp.getPositionWorldOnA())
 print("dt",env.config["physics_world_step_size"])
 for j in range(3):
    mapped=body.getTransform().getMat().xformPoint(local)
    print("offset",j,"xyz discrepancy",np.linalg.norm(np.array(mapped)-target),"pose",pose(a),"h",road(r,pose(a),.0375)[1],"sat",separating_gap(pose(a),l,length,width))
    for tilt in (False,True):
        tf=body.getTransform(); hpr=tf.getHpr()
        if not tilt: hpr[1]=hpr[2]=0
        dummy.setTransform(TransformState.makePosHpr(tf.getPos(),hpr))
        print("offset contact",j,"tilt",tilt,[c.getManifoldPoint().getDistance() for c in world.contactTestPair(dummy,line).getContacts()])
    env.engine.physics_world.dynamic_world.doPhysics(.02,1,.02)
finally:env.close()
