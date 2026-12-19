import json,csv,sys,numpy as np,glob,os
def report(f):
 rows=[json.loads(l) for l in open(f) if l.endswith('}\n')]
 for i in sorted({r['seed'] for r in rows}):
  a=[r for r in rows if r['seed']==i]
  info=a[-1]['info']
  v=np.array([r['speed'] for r in a])
  yield dict(experiment=os.path.basename(f)[:-6],seed=i,steps=len(a),result='crash' if info['crash'] else 'out' if info['out_of_road'] else 'success' if info['arrive_dest'] else 'timeout' if a[-1]['trunc'] else 'cap',arrived=int(info['arrive_dest']),out=int(info['out_of_road']),crash=int(info['crash']),timeout=int(a[-1]['trunc']),progress=round(info['route_completion'],3),sqp_fail=sum(r['status']!=1 for r in a),psi_negative=sum(r.get('psi1',0)<-1e-4 for r in a) if 'psi1'in a[0] else '-',slack=sum(r['slack']>.0001 for r in a),unsafe_pred=sum(r['h']<0 for r in a),avg_v=round(v.mean(),2),slow=sum(v[30:]<.5),lat_rms=round(np.sqrt(np.mean([r['lat']**2 for r in a])),3),ret=round(sum(r['reward'] for r in a),2))
if __name__=='__main__':
 rows=[r for f in (sys.argv[1:] or ['../ctbr_review/panel.jsonl']+sorted(glob.glob('*.jsonl'))) for r in report(f)]
 for stream in [sys.stdout,open('summary.csv','w')]:
  w=csv.DictWriter(stream,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
