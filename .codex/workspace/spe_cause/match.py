import json,numpy as np,glob
d=np.load('../spe200/series.npz')
orig=np.array([d['eval_hocbf_eval9-psi0_'+k] for k in ['vec0','vec1','vec2','left','right']]).T
for f in sorted(glob.glob('pert[0-9]*.jsonl'))+['replay30.jsonl']:
 a=list(map(json.loads,open(f)))
 x=np.array([r['p1'][0] for r in a]);n=min(len(x),len(orig))
 print(f,len(a),*(round(np.mean(abs(x[i:j]-orig[i:j])),4) for i,j in [(68,115),(115,130),(130,160),(160,n)] if j<=n and j>i),np.round(x[159:164,0],3))
print('original',np.round(orig[159:164,0],3))
