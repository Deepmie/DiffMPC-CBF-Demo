from metadrive_parallel.env.config import get_config
from metadrive.envs import MetaDriveEnv
from metadrive.utils.utils import get_object_from_node
from stats import load
import numpy as np
env=MetaDriveEnv(get_config(10,201,False))
try:
 env.reset(seed=203)
 for i,act in enumerate(load("trace")['act']):
  _,_,term,trunc,info=env.step(act)
  if i>=125:
   ego=env.agent
   n=ego.chassis.node()
   world=env.engine.physics_world.dynamic_world
   for contact in world.contactTest(n,True).getContacts():
    n1,n2=contact.getNode0(),contact.getNode1()
    if n1.getName()!=n2.getName():continue
    v1=get_object_from_node(n1);v2=get_object_from_node(n2)
    p=contact.getManifoldPoint()
    print('CONTACT',i+1,v1.position,v2.position,v1.LENGTH,v2.LENGTH,p.getDistance(),p.getPositionWorldOnA(),p.getPositionWorldOnB(),p.getNormalWorldOnB())
finally:env.close()
