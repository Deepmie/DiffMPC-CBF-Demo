"""Progress and termination details, using the trainer's definition of safe arrival."""
import csv
from collections import Counter
from itertools import groupby
from check import read
from pathlib import Path

names = ['warm','cold','cold1','warm_scaled','cold_scaled','warm_scaled_m30']
for name in names:
    if not Path(name+'.jsonl').exists(): continue
    seq=read(name)
    if not seq: continue
    end=seq[-1]
    invalid=[(rs[0]['k'],rs[-1]['k']) for valid,items in groupby(seq,key=lambda r:r['valid'])
             if not valid and (rs:=list(items))]
    print(name,len(seq),Counter(r['status'] for r in seq),
          round(end['completion'],4),[k for k in ('arrive_dest','crash','out_of_road','white','yellow','term','trunc') if end[k]])
    if len(seq)>=200:
        print('after 200 actions',seq[199]['completion'],Counter(r['status'] for r in seq[:200]))
    print('nonconverged spans (inclusive, k starting at 0)',invalid)
    for i in [1,2]:
        print(('vehicle' if i==1 else 'road'),'risk steps kept / total',
              sum(r['valid'] and r['loss'][i]>0 for r in seq),sum(r['loss'][i]>0 for r in seq))
if Path('render.jsonl').exists():
    seq=read('render')
    print('render',len(seq),'matching plans through common prefix',all(r['z']==s['z'] for r,s in zip(seq,read('warm'))))
