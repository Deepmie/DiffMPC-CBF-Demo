"""Recompute the training objective on recorded plans without retraining."""
from analysis import *
for tag in ('base','slow'):
    rows=[]
    for seed,seq in sorted(read(tag).items()):
        for r in seq:
            if r['st']!='CONVERGED':continue
            b=np.asarray(r['b'])[1:]
            # Inactive vehicle barriers are set to 1, so they give zero risk.
            rows.append([seed,r['k'],max(0,.2-b[:,3:].min())**2,max(0,.5-b[:,:3].min())**2])
    x=np.array(rows)
    k=max(1,len(rows)//10)
    weights=np.full((len(rows),2),.3/len(rows))
    for j in range(2):weights[np.argsort(-x[:,j+2],kind='stable')[:k],j]+=.7/k
    costs=x[:,2:]*weights
    result=[]
    for seed in range(201,211):
        take=(x[:,0]==seed)
        result.append(dict(seed=seed,valid=take.sum(),positive_road=int(sum(x[take,2]>1e-10)),
              road=costs[take,0].sum(),vehicle=costs[take,1].sum(),share_road=costs[take,0].sum()/max(1e-14,costs[:,0].sum())))
    write(tag+'_share',result)
    print(tag,'N',len(rows),'k',k,'road,vehicle unweighted losses',costs.sum(0))
    for row in result:print(row['seed'],row['positive_road'],round(row['share_road']*100,2),'%')
