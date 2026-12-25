import numpy as np, json,csv
from pathlib import Path
modes=['initial','joint','split','masked','guarded']
d=np.load('inputs.npz')
ref=np.load('ref_b.npy')
hit=np.load('overlap.npy')
def save(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def compare(tag):
    fs={}
    for key in modes:
        path=Path(key,f'{tag}.npz')
        if key=='initial' and tag=='conflict':path=Path('conflict.npz')
        if path.exists():fs[key]=dict(np.load(path))
    ids=fs['initial']['ids']
    assert all(np.array_equal(f['ids'],ids) for f in fs.values())
    joint=np.logical_and.reduce([f['ok'] for f in fs.values()])
    print(tag,len(ids),'common',joint.sum(),[(k,int(f['ok'].sum())) for k,f in fs.items()])
    splits={'all':joint}
    if tag=='conflict':
        splits['body']=joint&hit[ids,1:].any((1,2))
        splits['ellipse']=joint&~hit[ids,1:].any((1,2))
    else:
        splits['ref_warning']=joint&((ref[ids,1:,:3]<.5).any((1,2))|(ref[ids,1:,3:]<.2).any((1,2)))
    rows=[]
    for name,ok in splits.items():
        for key,f in fs.items():
            track,hr,hv,road,veh,a,delta,v,vT=f['m'][ok].T
            row=dict(subset=name,mode=key,n=int(ok.sum()),converged=int(f['ok'].sum()),track=track.mean(),road_risk=road.mean(),vehicle_risk=veh.mean(),min_road=hr.mean(),min_vehicle=hv.mean(),min_veh_median=np.median(hv),hr_below0=int((hr<0).sum()),hv_below0=int((hv<0).sum()),accel=a.mean())
            rows.append(row)
            print(name,key, len(track),'track,road risk,veh risk,min road,min veh,min veh median,violations',np.round(list(row.values())[4:12],6))
    save(tag+'_summary',rows)
def branches():
    rows=[]
    for key in modes:
        path=Path(f'branch_{key}.jsonl')
        if not path.exists():continue
        seq=[json.loads(l) for l in open(path) if l.endswith('\n')]
        if not seq:continue
        print(key,len(seq),'out',[x['seed'] for x in seq if x['out']],'crash',[x['seed'] for x in seq if x['crash']],'SQP',sum(x['st']=='CONVERGED' for x in seq))
        for i in range(201,211):
            q=[x for x in seq if x['seed']==i]
            r=q[-1]
            rows.append(dict(mode=key,seed=i,start=r['start'],steps=len(q),out=r['out'],crash=r['crash'],min_actual_road=min(x['actual_rd'] for x in q),min_vehicle_proxy=min(x['actual_vh'] for x in q),converged=sum(x['st']=='CONVERGED' for x in q),completion=r['completion']))
    if rows:save('branch_summary',rows)
if __name__=='__main__':
    compare('test');compare('conflict');branches()
