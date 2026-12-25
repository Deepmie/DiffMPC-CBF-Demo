"""Cross-policy check on preexisting SPE 10 m/s branches from the two held-out seeds."""
from dy.predy.offline import *
import sys
sys.path.append('../mle_gap')
from common import margin, extended
root=Path('../mle_gap')
table={(a['seed'],a['k']):a for a in map(json.loads,open('../mle10/base.jsonl'))}
init=[];us=[];ys=[];refs=[]
for s in (209,210):
    x=np.load(root/f'data/base{s}.npz')['before']
    for row in map(json.loads,open(root/f'data/open{s}.jsonl')):
        if len(row['states'])!=15 or row['crash']:continue
        i=row['k'];rec=table[s,i]
        ref=np.c_[rec['pref'],rec['psi'],rec['left'],rec['right']]
        init.append(x[i]);us.append(np.array(rec['z'])[:15,4:6])
        ys.append(np.array(row['states'])[:,:4]);refs.append(ref[1:])
init=np.array(init)
init=np.c_[init[:,:3],extended(init)]
us,ys,refs=map(np.stack,[us,ys,refs])
m=make_dynamic('cpu')
old=torch.load('../../../log/dy-ctbr-mle/ckpt/pretrain_latest.pt',map_location='cpu',weights_only=True)
new=torch.load('fit/dynamic_best.pt',map_location='cpu',weights_only=True)
print('complete noncollision',len(init))
with torch.no_grad():
 for key,weights in [('old',{k.removeprefix('_dynamic.'):v for k,v in old['state_dict'].items() if k.startswith('_dynamic.')}),('new',new['dynamic'])]:
    m.load_state_dict(weights)
    state=torch.from_numpy(init)
    seq=[]
    for u in torch.from_numpy(us).unbind(1):
        state=m._define_dynamic_equation(torch.cat([state,u],dim=1),{})
        seq.append(state[:,:4].numpy())
    pred=np.stack(seq,1)
    print(key,'pos 1/5/15',np.linalg.norm((pred-ys)[:,:,[0,1]],axis=-1).mean(0)[[0,4,14]],'margin 15',np.abs(margin(pred,refs).min((1,2))-margin(ys,refs).min((1,2))).mean())
