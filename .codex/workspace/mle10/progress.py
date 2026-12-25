from analysis import *
for tag in ('base','slow'):
    data=read(tag)
    print(tag, max(map(len,data.values())))
    for seed,seq in sorted(data.items()):
        end=seq[-1]
        if end['term'] or len(seq)!=sum(r['st']=='CONVERGED' for r in seq):
            print(seed,len(seq),round(end['completion'],3),Counter(r['st'] for r in seq),[k for k in ('arrive_dest','white','yellow','out_of_road','crash') if end[k]])
