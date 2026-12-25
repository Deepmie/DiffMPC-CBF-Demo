from analysis import *
import sys
def audit(tag):
    rows=[]
    for seed,seq in read(tag).items():
        end=seq[-1]
        stats={'seed':seed,'steps':len(seq),'sqp':sum(r['st']=='CONVERGED' for r in seq)/len(seq),'out':end['out_of_road'],'arrival':end['arrive_dest'],'last_lane':end['lane']}
        for group,items in [('ep',seq),('tail',seq[-10:])]:
            valid=[r for r in items if r['st']=='CONVERGED']
            stats[group+'_n']=len(valid)
            for col,criterion in {
              'negative_h':lambda t:t['road_loss']>1e-10,
              'negative_future':lambda t:t['min_h_road'] < -1e-5,
              'within20cm':lambda t:t['min_h_road']<.20,
              'within30cm':lambda t:t['min_h_road']<.30,
              'psi_missed':lambda t:t['pred_psi1']>=-1e-5 and t['actual_psi1']<-.01,
              'crossed':lambda t:t['h1']>0 and t['actual_h1']<0
             }.items():
                stats[group+'_'+col]=sum(criterion(step(r)) for r in valid)
            stats[group+'_loss_sum']=sum(step(r)['road_loss'] for r in valid)
        rows.append(stats)
    write(tag+'_risk',rows)
    print(tag)
    for r in rows:
        print(r['seed'],r['out'],r['last_lane'],'n, negative h, negative future h, 20cm, 30cm, missed, crossed, penalty',*[round(float(v),4) for k,v in r.items() if k.startswith('tail')])
    print('Valid steps and weighted road loss sum')
    for f in [True,False]:
        print('out',f,*[sum(r[k] for r in rows if r['out']==f) for k in ['ep_n','ep_negative_future','ep_loss_sum']])
if __name__=='__main__':
    for a in sys.argv[1:]:audit(a)
