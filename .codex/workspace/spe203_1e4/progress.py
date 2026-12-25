from check import read, psi, np, collections
from pathlib import Path
for tag in ['warm','cold','render','warm_scaled','cold_scaled','warm_scaled1','warm1','cold1']:
    if not Path(tag+'.jsonl').exists():continue
    d=read(tag)
    if not d:continue
    print(tag,len(d),round(d[-1]['completion'],3),collections.Counter(r['status'] for r in d), 'last',d[-1]['status'],d[-1]['arrive_dest'],d[-1]['out_of_road'],d[-1]['crash'])
    if tag=='warm':
        for k in (56,57,58,60,100,120,140,160,180,199):
            if k<len(d): print(k,d[k]['status'],np.round(psi(d[k])[0][0],3))
