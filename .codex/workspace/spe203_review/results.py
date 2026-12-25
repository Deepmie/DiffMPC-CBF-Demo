from pathlib import Path
import numpy as np,json,csv

def read(tag):
    with open(tag+'.jsonl') as f:
        return [json.loads(row) for row in f]
def truck(r):
    return next((vid for vid,car in r['before'].items() if car[4]==5.74),None)
def summarize(tag,a):
    e=a[-1]
    if e['crash']:result='crash'
    elif e['out_of_road']:result='out'
    elif e['arrive_dest']:result='arrive'
    else:result='incomplete'
    valid=[r for r in a if r['valid']]
    track,veh,road=np.array([r['loss'] for r in valid]).T
    def risk(x):
        return .3*x.mean()+.7*np.sort(x)[-max(1,len(x)//10):].mean()
    contact=any(truck(e) in pair[:2] for pair in e['contacts'])
    return dict(tag=tag,result=result,steps=len(a),completion=e['completion'],truck_contact=contact,yellow=e['yellow'],valid=len(valid),track=track.mean(),veh=risk(veh),road=risk(road),loss=track.mean()+.5*(risk(veh)+risk(road)),n_negative=sum(r['z'][0][4]<0 for r in a),first_seen=next(r['k'] for r in a if truck(r)),truck_v100=a[100]['before'][truck(a[100])][3],early_share=track[:30].sum()/track.sum())
def export(tag,a):
    rows=[]
    for r in a:
        vid=truck(r)
        if vid not in r['ids']:continue
        j=r['ids'].index(vid)
        t=r['before'][vid]
        b=np.array(r['b'])[:,j]
        z=np.array(r['z'])
        k=r['k']
        error=None
        if k+15<len(a) and vid in a[k+15]['before']:
            error=np.linalg.norm(np.array(r['p'][15][j])-a[k+15]['before'][vid][:2])
        rows.append(dict(k=k,valid=r['valid'],slot=j,v=r['x'][3],truck_v=t[3],distance=np.linalg.norm(np.array(r['x'][:2])-t[:2]),a=z[0,4],steer=z[0,5],min_planned_a=z[:15,4].min(),h1=b[1],min_h=b[1:].min(),min_index=1+b[1:].argmin(),max_s2=z[:14,6+j].max(),s1=z[0,11+j],risk=r['loss'][1],min_road=np.min(np.array(r['b'])[1:,3:]),truck_error_15=error))
    write(tag+'.csv',rows)
def write(name,ls):
    with open(name,'w') as f:
        w=csv.DictWriter(f,ls[0].keys())
        w.writeheader()
        w.writerows(ls)
if __name__=='__main__':
    rows=[]
    for file in sorted(Path('.').glob('*.jsonl')):
        if file.stem.startswith('old'):continue
        a=read(file.stem)
        if len(a)<101:continue
        rows.append(summarize(file.stem,a))
        if file.stem in ('best','late','slow'):export(file.stem,a)
    write('rollouts.csv',rows)
