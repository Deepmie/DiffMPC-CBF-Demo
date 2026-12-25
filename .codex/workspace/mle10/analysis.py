import numpy as np
from collections import defaultdict,Counter
from itertools import groupby
import json,csv,sys
from pathlib import Path

def read(tag):
    data=defaultdict(list)
    for line in open(tag+'.jsonl'):
        if not line.endswith('\n'):continue
        r=json.loads(line)
        data[r['seed']].append(r)
    return data

def write(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def road(r,x):
    p=r['psi'][1]
    d=x[2]-p
    en=np.dot(np.array(x[:2])-r['pref'][1],[-np.sin(p),np.cos(p)])
    s=.15+2.2575*np.sqrt(np.sin(d)**2+.001)+.926*np.sqrt(np.cos(d)**2+.001)
    return np.array([r['left'][1][0]-en-s,r['right'][1][0]+en-s])

def step(r):
    b=np.array(r['b']);z=np.array(r['z']);g=np.array(r['g']);y=np.array(r['actual'])
    pred=road(r,z[1]);actual=road(r,y)
    assert np.max(abs(pred-b[1,3:]))<1e-6
    i=np.argmin(actual)
    p1=b[1:]-(1-g[:,:,0])*b[:-1]
    p2=p1[1:]-(1-g[:-1,:,1])*p1[:-1]
    s=np.maximum(-np.vstack([p1[0],p2]),0)
    psi_readout=actual-(1-g[0,3:,0])*b[0,3:]
    ang=z[:,2]-r['psi']
    err=np.sum((z[:,:2]-r['pref'])**2,1)+np.arctan2(np.sin(ang),np.cos(ang))**2+(z[:,3]-r['vr'])**2
    err[-1]*=10.
    return dict(seed=r['seed'],k=r['k'],status=r['st'],valid=r['st']=='CONVERGED',completion=r['completion'],
        x=r['x'][0],y=r['x'][1],v=r['x'][3],acc=z[0,4],steer=z[0,5],side=('left','right')[i],h0=b[0,i+3],
        h1=pred[i],actual_h1=actual[i],over=pred[i]-actual[i],pred_psi1=p1[0,i+3],actual_psi1=psi_readout[i],
        min_h_road=b[1:,3:].min(),min_h_veh=b[1:,:3].min(),road_slack=s[:,3:].max(),veh_slack=s[:,:3].max(),
        track=err.mean(),road_loss=.5*(np.maximum(-b[:,3:],0)**2).sum(1).mean(),
        veh_loss=.5*(np.maximum(.5-b[:,:3],0)**2).sum(1).mean(),
        near_road=max(0,.2-b[1:,3:].min())**2)
def evaluate(tag):
    result=[];allsteps=[]
    for seed,seq in sorted(read(tag).items()):
        r=seq[-1]
        end='arrive' if r['arrive_dest'] and not(r['out_of_road'] or r['crash']) else 'crash' if r['crash'] else ('yellow' if r['yellow'] else 'white' if r['white'] else 'out') if r['out_of_road'] else 'timeout' if r['trunc'] or len(seq)==500 else 'pending'
        rows=[step(t) for t in seq];allsteps+=rows
        valid=[t for t in rows if t['valid']];bad=[t for t in rows if not t['valid']]
        last=rows[-1]
        avg=lambda key:np.mean([t[key] for t in valid])
        tail=rows[-10:]
        result.append(dict(seed=seed,outcome=end,steps=len(rows),completion=r['completion'],converged=len(valid),sqp=len(valid)/len(rows),
            longest_bad=max([len(list(items)) for k,items in groupby(rows,key=lambda t:t['valid']) if not k] or [0]),
            last10_bad=sum(not t['valid'] for t in tail),last10_road_loss_steps=sum(t['valid'] and t['road_loss']>1e-10 for t in tail),
            last10_road_warning_steps=sum(t['valid'] and t['near_road']>1e-10 for t in tail),
            end_status=last['status'],side=last['side'],h0=last['h0'],pred=last['h1'],readout=last['actual_h1'],psi1=last['pred_psi1'],actual_psi1=last['actual_psi1'],
            end_road_slack=last['road_slack'],end_veh_slack=last['veh_slack'],
            veh_crash=r['crash_vehicle'],white=r['white'],yellow=r['yellow'],sidewalk=r['sidewalk'],
            nonzero_road_kept=sum(t['road_loss']>1e-10 for t in valid),nonzero_road_dropped=sum(t['road_loss']>1e-10 for t in bad),
            track=avg('track'),veh=avg('veh_loss'),road=avg('road_loss'),p95_over=np.quantile([t['over'] for t in valid],.95),
            failed=sum(t['status']=='FAILED' for t in rows),maxiter=sum(t['status']=='MAX_ITERATIONS' for t in rows)))
    write(tag+'_summary',result);write(tag+'_steps',allsteps)
    print(tag,len(allsteps),'length,completion,sqp',*[np.mean([r[k] for r in result]) for k in ['steps','completion','sqp']],Counter(r['outcome'] for r in result))
    for r in result:
        print(r['seed'],r['outcome'],r['steps'],round(r['completion'],3),r['converged'],r['longest_bad'],r['last10_bad'],r['last10_road_loss_steps'],r['last10_road_warning_steps'],r['end_status'],r['side'],np.round([r[k] for k in ('h0','pred','readout','psi1','actual_psi1','end_road_slack')],3))
    for group in ('arrive','out','all'):
        ids=[r['seed'] for r in result if group=='all' or (r['outcome']=='arrive' if group=='arrive' else r['outcome'] in ['white','yellow','out'])]
        keep=[t for t in allsteps if t['seed'] in ids and t['valid']]
        if keep: print(group,len(keep),'loss',*[np.mean([t[k] for t in keep]) for k in ('track','veh_loss','road_loss')])
if __name__=='__main__':
    for tag in sys.argv[1:]:evaluate(tag)
