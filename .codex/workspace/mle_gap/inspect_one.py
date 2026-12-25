from common import *
for tag in ['base','slow']:
 D=load(tag);x,y,z,r,seed,k,V=[D[q] for q in ['x','y','z','r','seed','k','valid']]
 p=z[:,1,:4];u=z[:,0,4:6]; ext=extended(x)
 dy=local(x,y);pred=local(x,p);err=pred-dy
 g=margin(y,r[:,1]);gp=margin(p,r[:,1]);h=g.min(1);hp=gp.min(1)
 print(tag,'n',len(x),'valid',V.sum(),'discrepancy',np.max(abs(nominal(x,u)-pred)[V],0))
 print('ctrl saturation', (np.abs(D['act'][V])>.999999).sum(0))
 for key,mask in [('valid',V),('steer<5',V&(abs(u[:,1])<.0873)),('steer>20',V&(abs(u[:,1])>.3491)),('danger',V&(h<.2)),('all',np.ones(len(x),bool))]:
    e=err[mask]
    print(key,'MAE dx,dy,deg,v',np.round(np.mean(abs(e),0)*[1,1,180/np.pi,1],4),{k:round(float(v),4) for k,v in metrics(hp[mask],h[mask]).items()})
 print('curvature veering', 'MAE on same geometry after substituting pred component')
 for key,q in [('yaw only',np.c_[y[:,:2],p[:,2]]),('pos only',np.c_[p[:,:2],y[:,2]])]:
    e=margin(q,r[:,1]).min(1)-h
    print(key,abs(e[V]).mean(),abs(e[V&(h<.2)]).mean())
 mask=V&(~D['done'])&(np.roll(seed,-1)==seed)
 gn=margin(y,np.roll(r[:,0],-1,axis=0)).min(1)
 print('geometry change at next step MAE, 95pct, max',abs(gn-h)[mask].mean(),np.quantile(abs(gn-h)[mask],[.95,1]))
 for thr in [0,.2]:
    print('pred15 safe but actual1<thr',thr,int(((margin(z[:,1:],r[:,1:]).min((1,2))>=.2)&(h<thr)&V).sum()))
 print('actuation speed err',*[round(float(err[V&cond,3].mean()),5) for cond in [u[:,0]>0,u[:,0]<0]])
 if tag=='base':
    for idx in np.flatnonzero((seed==206)&(k>=65)&(k<=70)):
        print('206',k[idx],'v,vy,yaw,prevsteer',ext[idx].round(3),'a,d',u[idx].round(3),'pred',pred[idx].round(3),'actual',dy[idx].round(3),'h',hp[idx].round(3),h[idx].round(3))
