from check import read,np,psi,collections
from summarize import save,road,lateral
from pathlib import Path
from itertools import groupby
cases={'base':'../spe203_restart/warm','cold':'../spe203_restart/cold','s202':'../spe203_restart/s202','s204':'../spe203_restart/s204','large':'../spe203_1e4/warm','road30':'../spe203_restart/road30'}
cases.update({key:key for key in ('margin','pos','dyn','both','pos202','pos204','margin202','margin204')})
def run(name,filename):
    if not Path(filename+'.jsonl').exists():return
    seq=read(filename)
    if not seq:return
    r=seq[-1]
    result='arrive' if r['arrive_dest'] and not (r['out_of_road'] or r['crash']) else 'crash' if r['crash'] else 'yellow' if r['yellow'] else 'white' if r['white'] else 'out' if r['out_of_road'] else 'timeout' if r['trunc'] or len(seq)==500 else 'pending'
    margin=.3 if name=='road30' else .15 if name.startswith('margin') or name=='both' else .0375
    rows=[]
    for r in seq:
        s=np.array(r['z'])[1,:4]
        b=np.array(r['b'])
        hp=road(r,s,margin)
        np.testing.assert_allclose(hp,b[1,3:],atol=1e-7)
        ha=road(r,r['actual'],margin)
        ix=int(ha.argmin())
        newpos=road(r,r['actual'][:2]+list(s[2:]),margin)
        p,q=psi(r)
        rows.append(dict(k=r['k'],valid=r['valid'],status=r['status'],speed=r['x'][3],steer=r['z'][0][5],
            side='right' if ix else 'left',h0=b[0,3+ix],pred=hp[ix],pos_only=newpos[ix],actual=ha[ix],hmin=b[1:,3:].min(),over=hp[ix]-ha[ix],
            lat=lateral(r,s)-lateral(r,r['actual']),yaw=np.arctan2(np.sin(s[2]-r['actual'][2]),np.cos(s[2]-r['actual'][2])),
            psi1=p[0,3+ix],psi1_readout=ha[ix]-(1-r['g'][0][3+ix][0])*b[0,3+ix],road_slack=max(0.,-min(p[0,3:].min(),q[:,3:].min())),veh_slack=max(0.,-min(p[0,:3].min(),q[:,:3].min()))))
    save(name+'_steps',rows)
    valid=[a for a in rows if a['valid']]
    final=rows[-1]
    print(name,len(seq),result,round(100*r['completion'],2),len(valid),'last',r['status'],*[round(final[key],4) for key in ('h0','pred','actual','hmin','road_slack')])
    return dict(name=name,result=result,steps=len(seq),pct_completed=100*r['completion'],valid=len(valid),sqp_pct=100*len(valid)/len(seq),
               longest_nonconverged=max((len(list(items)) for ok,items in groupby(seq,key=lambda r:r['valid']) if not ok),default=0),
               psi1_missed=sum(a['psi1']>=-1e-6 and a['psi1_readout']<-.01 for a in valid),
               margin=margin,lat_mae=np.mean([abs(a['lat']) for a in valid]),yaw_mae=np.mean([abs(a['yaw']) for a in valid]),
               over_p95=np.quantile([a['over'] for a in valid],.95),over_p95_abs=np.quantile([abs(a['over']) for a in valid],.95),
               slack_road_steps=sum(a['road_slack']>1e-5 for a in valid),slack_veh_steps=sum(a['veh_slack']>1e-5 for a in valid),
               end_status=r['status'],end_h0=final['h0'],end_pred=final['pred'],end_actual=final['actual'],end_slack=final['road_slack'])
if __name__=='__main__':
 save('summary',[v for name,f in cases.items() if (v:=run(name,f))])
