"""Compare the training objective, visualizer's objective, and episode outcomes."""
from pathlib import Path
import csv
import numpy as np
from check import read, psi
from geometry import separating_gap


def lateral(r, x):
    t = r['psi'][1]
    return (np.array(x[:2]) - r['pref'][1]) @ np.array([-np.sin(t), np.cos(t)])


def road(r, x, margin):
    angle = x[2] - r['psi'][1]
    edge = 2.2575 * np.sqrt(np.sin(angle)**2 + .001) + .926 * np.sqrt(np.cos(angle)**2 + .001) + margin
    en = lateral(r, x)
    return np.array([r['left'][1][0] - edge - en, r['right'][1][0] - edge + en])


def save(file, rows):
    with open(file + '.csv', 'w') as dst:
        w = csv.DictWriter(dst, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def analyze(tag):
    trace = read(tag)
    if not trace or not (trace[-1]['term'] or trace[-1]['trunc'] or len(trace) == 500): return
    steps = []
    for r in trace:
        b = np.array(r['b'])
        z = np.array(r['z'])
        p, q = psi(r)
        slack = np.maximum(0, -np.vstack([p[0], q]))
        margin = .30 if tag.endswith('_m30') else .15 / 4
        np.testing.assert_allclose(road(r, z[1], margin), b[1, 3:], atol=1e-7)
        actual = road(r, r['actual'], margin)
        gap = min((separating_gap(r['actual'], v, v[4], v[5]) for v in r['after'].values()),
                  default=np.inf)
        panel = r['loss'][0] + .5 * np.square(np.maximum(
            .5 - b[:, :3], 0)).sum(1).mean() + .5 * (np.maximum(-b[:, 3:], 0)**2).sum(1).mean()
        steps.append(
            dict(k=r['k'],
                 status=r['status'],
                 v=r['x'][3],
                 a=z[0, 4],
                 steer=z[0, 5],
                 sat_gap=gap,
                 slack_v=slack[:, :3].max(),
                 slack_r=slack[:, 3:].max(),
                 lat_error=lateral(r, r['actual']) - lateral(r, z[1]),
                 hmin_v=b[1:, :3].min(),
                 hmin_r=b[1:, 3:].min(),
                 next_road_pred=b[1, 3:].min(),
                 next_road_actual=actual.min(),
                 risk_veh=r['loss'][1],
                 risk_road=r['loss'][2],
                 panel=panel))
    save(tag + '_steps', steps)
    good = [r for r in trace if r['valid']]
    tr, veh, rd = np.array([r['loss'] for r in good]).T
    risk = lambda a: .3 * a.mean() + .7 * np.sort(a)[-max(1, len(a) // 10):].mean()
    result = 'arrive' if r['arrive_dest'] and not (r['crash'] or r['out_of_road']) else (
        'crash' if r['crash'] else
        ('white' if r['white'] else 'yellow' if r['yellow'] else 'out' if r['out_of_road'] else 'timeout'
         ))
    return dict(
        tag=tag,
        result=result,
        steps=len(trace),
        completion=r['completion'],
        converged=len(good),
        nonconverged=len(trace) - len(good),
        failed=sum(r['status']=='FAILED' for r in trace),
        max_iterations=sum(r['status']=='MAX_ITERATIONS' for r in trace),
        non_descent=sum(r['status']=='NON_DESCENT' for r in trace),
        risk_veh_excluded=sum(not r['valid'] and r['loss'][1]>0 for r in trace),
        risk_road_excluded=sum(not r['valid'] and r['loss'][2]>0 for r in trace),
        safe_arrive=int(result=='arrive'),
        sqp_sr=len(good) / len(trace),
        loss=tr.mean() + .5 * (risk(veh) + risk(rd)),
        track=tr.mean(),
        veh=.5 * risk(veh),
        road=.5 * risk(rd),
        perf_loss_200=np.mean([s['panel'] for s in steps[:200]]),
        max_sv_valid=max(s['slack_v'] for s in steps if s['status'] == 'CONVERGED'),
        max_sr_valid=max(s['slack_r'] for s in steps if s['status'] == 'CONVERGED'),
        max_lat_error=max(abs(s['lat_error']) for s in steps),
        min_gap=min(s['sat_gap'] for s in steps),
        step200_completion=trace[199]['completion'] if len(trace) >= 200 else None,
        road_optimism_p95=np.quantile([s['next_road_pred'] - s['next_road_actual'] for s in steps], .95),
        underestimated_steps=sum(s['next_road_actual'] < .2 <= s['next_road_pred'] for s in steps),
        last_road_pred=steps[-1]['next_road_pred'],
        last_road_actual=steps[-1]['next_road_actual'],
        last_lat_error=steps[-1]['lat_error'])


if __name__ == '__main__':
    names = ['warm', 'cold', 'cold_scaled', 'warm_scaled', 'cold1', 'warm_scaled_m30']
    rows = [analyze(n) for n in names if Path(n + '.jsonl').exists()]
    save('summary', [r for r in rows if r])
    for tag in names:
        if not Path(tag+'.jsonl').exists(): continue
        seq=read(tag)
        bad=[r for r in seq if not r['valid']]
        longest,streak=0,0
        for r in seq:
            streak=0 if r['valid'] else streak+1
            longest=max(longest,streak)
        print(tag,len(seq),'unconverged',len(bad),'longest streak',longest)
        print('excluded steps with nonzero vehicle, road risk',
              [sum(r['loss'][j]>0 for r in bad) for j in [1,2]])
    a,b=read('warm'),read('render')
    print('identical plans',len(a),len(b),len(a)==len(b) and all(u['z']==v['z'] for u,v in zip(a,b)))
