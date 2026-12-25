from analysis import *
for name in ['base','slow']:
    scores=list(csv.DictReader(open(name+'_summary.csv')))
    assert len(scores)==10 and all(r['outcome']!='pending' for r in scores)
    seqs=read(name)
    for seed,seq in seqs.items():
        assert [r['k'] for r in seq]==list(range(len(seq)))
        assert all(not (r['term'] or r['trunc']) for r in seq[:-1])
        assert len(seq)==500 or seq[-1]['term'] or seq[-1]['trunc']
    stats={k:np.mean([float(r[k]) for r in scores]) for k in ['steps','completion','sqp']}
    print(name,stats)
    totals={key:np.average([float(r[key]) for r in scores],weights=[int(r['converged']) for r in scores]) for key in ['track','veh','road']}
    loss=sum(totals.values())
    print('weighted components',totals,'sum',loss)
    log=Path(name+'.log').read_text().splitlines()
    np.testing.assert_allclose(loss,float(next(s.split()[1] for s in log if s.startswith('policy '))),rtol=1e-7)
    assert len([s for s in log if s.startswith('grad ') and s.endswith('True')])==3
    if name=='base':
        np.testing.assert_allclose(list(stats.values()),[180.7,.7990569081512526,.9440967132601091],rtol=0,atol=1e-10)
        assert sum(r['outcome']=='arrive' for r in scores)==6
        assert sum(r['outcome'] in ('white','yellow','out') for r in scores)==4
        assert not any(r['veh_crash']=='True' for r in scores)
video=list(csv.DictReader(open('video_check.csv')))
print('video samples',len(video),min(float(r['IoU']) for r in video))
assert all(r['frames']==r['steps'] for r in video)
assert all(float(r['IoU'])>.96 for r in video)
