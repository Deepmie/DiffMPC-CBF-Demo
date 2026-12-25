import numpy as np
a=np.genfromtxt('spe203+10.csv',delimiter=',',names=True)
def report(a):
 print('N',len(a),'max safe',a['safe_arrive'].max(),np.where(a['safe_arrive']==a['safe_arrive'].max())[0],'counts',np.unique(a['safe_arrive'].round(1),return_counts=True))
 keys=[k for k in ['safe_arrive','out','crash','completion','episode_len','sqp_sr','policy','track','road','veh'] if k in a.dtype.names]
 print(*keys)
 for i,j in [(0,1),(0,5),(0,10),(0,20),(len(a)-20,len(a)),(len(a)-10,len(a)),(0,len(a)),*([(68,69)] if len(a)<100 else []),*[(i,min(len(a),i+10)) for i in range(10,len(a),10) if len(a)<100]]:
    print(i,j-1,*[round(a[k][i:j].mean(),5) for k in keys])
report(a)
print('all', (a['safe_arrive']+a['crash']+a['out']).round(4).min(),(a['safe_arrive']+a['crash']+a['out']).round(4).max())
print('duplicate risk data?',np.array_equal(a['rd_mean'],a['veh_mean']))
print('drop decomposition')
for n in (10,20):
    d={k:a[k][:n].mean()-a[k][-n:].mean() for k in ['policy','track','veh','road']}
    print(n,d, d['track']/d['policy'])
print('correlate with safe, out, sqp, epoch. and first diff with safe')
for k in a.dtype.names:
 print(k,*(round(np.corrcoef(a[k],a[j])[1,0],3) for j in ['safe_arrive','out','sqp_sr','epoch']),round(np.corrcoef(np.diff(a[k]),np.diff(a['safe_arrive']))[1,0],3))
print('epochs with 0.8', np.where(a['safe_arrive']>.79)[0])
print('old')
report(np.genfromtxt('exp.csv',delimiter=',',names=True))
