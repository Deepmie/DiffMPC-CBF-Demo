from models import *
import torch,time
def transitions(a):
    xx=[];yy=[];uu=[];ss=[]
    ix={(s,k):i for i,(s,k) in enumerate(zip(a['seed'],a['k']))}
    for f in sorted(Path('data').glob('open*.jsonl')):
        for row in map(json.loads,open(f)):
            i=ix[row['seed'],row['k']]
            seq=np.array(row['states']);n=len(seq)-int(row['crash'])
            if n<1:continue
            xx.append(np.vstack([a['x'][i],seq[:-1]])[:n])
            yy.append(seq[:n])
            uu.append(a['z'][i,:n,4:6])
            ss.extend([row['seed']]*n)
    return np.concatenate(xx),np.concatenate(yy),np.concatenate(uu),np.array(ss)
def inertial(e,u):
    v,b,w,p=e.T
    return np.column_stack([.1*np.sqrt(np.maximum(v*v-b*b,0)),.1*b,.1*w,v+.1*u[:,0],b,w])
def feats(e,u):
    v,b,w,p=e.T;a,d=u.T
    return np.column_stack([v,b,w,p,a,d,b*w,b*b,w*v,d*v,a*d,abs(a),abs(d),v*v,d-b*.1,p-d])
def nnfit(X,Y,s):
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('highest')
    layers=[X.shape[1],48,48,6];B=10
    weights=[torch.nn.Parameter(torch.randn(B,p,q,device=device)*np.sqrt(1/p)) for p,q in zip(layers,layers[1:])]
    bias=[torch.nn.Parameter(torch.zeros(B,1,q,device=device)) for q in layers[1:]]
    # Statistics computed within fold only. Vectorize independent fits.
    scales=[];x=[];y=[]
    for seed in range(201,211):
        xt=X[s!=seed];yt=Y[s!=seed]
        mu=xt.mean(0);sd=xt.std(0).clip(1e-6);ym=yt.mean(0);ys=yt.std(0).clip(1e-6)
        scales.append((mu,sd,ym,ys))
        x.append(torch.tensor((xt-mu)/sd,device=device,dtype=torch.float32))
        y.append(torch.tensor((yt-ym)/ys,device=device,dtype=torch.float32))
    n=torch.tensor([len(v) for v in x],device=device)
    x,y=[torch.nn.utils.rnn.pad_sequence(z,batch_first=True) for z in [x,y]]
    def forward(a):
        for i,(w,b) in enumerate(zip(weights,bias)):
            a=a.bmm(w)+b
            if i<2:a=torch.nn.functional.silu(a)
        return a
    opt=torch.optim.Adam(weights+bias,lr=.003)
    for it in range(2800):
        if it==2100:opt.param_groups[0]['lr']=.0008
        idx=(torch.rand(B,384,device=device)*n[:,None]).long();f=torch.arange(B,device=device)[:,None]
        pred=forward(x[f,idx])
        loss=torch.nn.functional.smooth_l1_loss(pred,y[f,idx],beta=.2)
        opt.zero_grad();loss.backward();opt.step()
        if it%700==0: print('iter',it,loss.item())
    for i,sc in enumerate(scales):
        yield [*sc,*[v[i].detach().cpu().numpy() for v in weights+bias]]
def nnroll(params,x,us):
    mu,sd,ym,ys,w0,w1,w2,b0,b1,b2=params
    def silu(x):return x/(1+np.exp(-x.clip(-60,60)))
    st=x[:,:4];e=extended(x);preds=[]
    for u in us.transpose(1,0,2):
        a=(feats(e,u)-mu)/sd
        res=silu(silu(a@w0+b0)@w1+b1)@w2+b2
        dy=inertial(e,u)+res*ys+ym
        st=global_xy(st,dy)
        e=np.column_stack([st[:,3],dy[:,4:6],u[:,1]])
        preds.append(st)
    return np.stack(preds,1)
def train():
    a,pool=cv_traces()
    x,y,u,s=transitions(a)
    print('branch transitions',len(s))
    m=pool['valid']&~pool['crash']
    x,y,u,s=[np.concatenate([v,w[m]]) for v,w in zip([x,y,u,s],[pool['x'],pool['y'],pool['z'][:,0,4:6],pool['seed']])]
    print('total',len(x))
    ext=extended(x);tgt=np.c_[local(x,y),extended(y)[:,1:3]]
    res=tgt-inertial(ext,u)
    pred={key:np.zeros_like(a['z'][:,1:,:4]) for key in ['branchridge','mlp']}
    for j,params in enumerate(nnfit(feats(ext,u),res,s)):
        seed=201+j;tr=s!=seed;test=a['seed']==seed
        testx=a['x'][test];testu=a['z'][test,:15,4:6]
        md=Ridge(model_inputs(ext[tr],u[tr],'full'),np.c_[tgt[tr,:4]-nominal(x[tr],u[tr]),tgt[tr,4:]])
        pred['branchridge'][test]=rollout(md,'full',testx,testu)
        pred['mlp'][test]=nnroll(params,testx,testu)
        np.savez('data/fold%d.npz'%seed,**{f'a{k}':v for k,v in enumerate(params)})
    p=dict(np.load('preds.npz'))
    p.update(pred)
    np.savez_compressed('rich.npz',**pred)
    eval_run(a,p)
if __name__=='__main__':train()
