from common import *
rows=list(csv.DictReader(open('perturb.csv')))
out=[]
for step in [1,5]:
    for lo,hi in [(0,5),(5,20),(20,38)]:
        subset=[r for r in rows if r['sample']=='True' and int(r['step'])==step and lo<=abs(float(r['delta_deg']))<hi]
        vals=np.array([[float(r['diff_h_cm']) for r in subset if r['model']==k] for k in ['actual','nominal','mlp']])
        obs,nom,net=vals
        out.append(dict(step=step,lo=lo,hi=hi,n=len(obs),seeds=len(set(r['seed'] for r in subset)),obs_med=np.median(abs(obs)),
            nom_med=np.median(abs(nom)),net_med=np.median(abs(net)),nom_mae=abs(nom-obs).mean(),net_mae=abs(net-obs).mean()))
write('sensitivity',out)
