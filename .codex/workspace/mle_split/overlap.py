from probe import *
r=np.load('ref_b.npy')
q=d['psiref'][...,0,None]
p=d['psivc'][...,0]
dx,dy=(d['pvc']-d['pref'][:,:,None,:]).transpose(3,0,1,2)
def radius(theta,phi,L,W):
    return .5*(np.abs(np.cos(theta-phi))*L+np.abs(np.sin(theta-phi))*W)
sep=[]
for angle in [q,p,q+np.pi/2,p+np.pi/2]:
    sep.append(abs(dx*np.cos(angle)+dy*np.sin(angle))-radius(angle,q,4.515,1.852)-radius(angle,p,d['lenvc'][:,None,:],d['widvc'][:,None,:]))
hit=(np.max(sep,axis=0)<=0)&(d['maskvc'][:,None,:]>0)
hard=(r[:,1:,:3]<0).any((1,2))
print('rect overlaps by future step, protected envelope',
      (hit[:,1:]).any(-1).sum(0),(r[:,1:,:3]<0).any(-1).sum(0))
print('total rectangle hits',hit[:,1:].any((1,2)).sum())
for i in range(201,211):
 s=d['seed']==i
 print('seed',i,'overlap',hit[s,1:].any((1,2)).sum(),'hard',hard[s].sum(),'h0<0 on ref', (r[s,0,:3]<0).any(1).sum())
xx=d['x']
print('offset of ref at t=0',np.quantile(np.linalg.norm(xx[:,:2]-d['pref'][:,0],axis=-1),[.5,.9,.99,1]))
np.save('overlap.npy',hit)
