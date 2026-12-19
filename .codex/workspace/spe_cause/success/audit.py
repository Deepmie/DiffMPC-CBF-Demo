import torch,json
def record(name,k,m,i,env,x,z,h,info,pref,ps,p,yaw,st,action):
 a=z[i].detach()
 g=m._gamma[i].detach()
 b=h[i].detach()
 u=b[1:]-(1-g[:,:,0])*b[:-1]
 q=u[1:]-(1-g[:-1,:,1])*u[:-1]
 dv=m._solution[2][i].detach().reshape(15,-1)
 row=dict(k=k,status=int(st[i]),iters=m.iterations,reg=float(m._qp_regs[i]),x=x[i].tolist(),plan=a.tolist(),g=g.tolist(),h=b.tolist(),p1=u.tolist(),p2=q.tolist(),dual=dv[:,:10].tolist(),ids=[str(v).split('|')[0] for v in env._vids[i]],act=action.tolist(),pref=pref[i].tolist(),ps=ps[i].tolist(),obs=p[i,0].tolist(),yaw=yaw[i,0].flatten().tolist(),**{key:info[key] for key in ('before','after','contacts','ego_size','yellow')},progress=float(info['route_completion']),crash=bool(info['crash']),out=bool(info['out_of_road']),success=bool(info['arrive_dest']))
 with open(name+'.jsonl','w' if k==0 else 'a') as f: print(json.dumps(row),file=f)
 if not k%25 or row['crash'] or row['out'] or row['success']:print(name,k,row['progress'],row['crash'],row['out'],row['success'],flush=True)

def gradients(*args):
 from grad import compute
 compute(*args)
