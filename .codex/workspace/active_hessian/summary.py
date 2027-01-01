"""Summaries with completeness, paired-input and returned-point checks."""
from collections import Counter
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median

RESULTS = Path('results')
MODES = ('dynamics', 'active')


def load(name):
    return [json.loads(line) for line in (RESULTS / (name + '.jsonl')).read_text().splitlines()]


def key(r):
    return r['seed'], r['frame'], r['warm']


def success(r):
    if r['status'] != 1:
        return False
    assert len(r['kkt']) == 6 and all(v < 1e-3 for v in r['kkt'])
    return True


def stats(rows):
    ok = [a for a in rows if success(a)]
    calls = sorted(a['calls'] for a in rows)
    return (f"{len(ok)}/{len(rows)} ({100*len(ok)/len(rows):.2f}%) "
            f"calls={mean(calls):.2f} median={median(calls)} p95={calls[(95*len(rows)-1)//100]} "
            f"ok<=20={sum(a['calls'] <= 20 for a in ok)} "
            f"mean_s={mean(r['seconds'] for r in rows):.3f} "
            f"backtracks={sum(r['backtracks'] for r in rows)} "
            f"failed_before_search={sum(not r['trials'] and not success(r) for r in rows)} "
            f"failures={dict(Counter(r['status'] for r in rows if not success(r)))}")


def compare(left, right):
    assert left.keys() == right.keys() and len(left) == 180
    both = []
    counts = Counter()
    for k, a in left.items():
        b = right[k]
        counts[success(a), success(b)] += 1
        if success(a) and success(b):
            both.append((a, b))
    gaps = [abs(a['obj'] - b['obj']) for a, b in both]
    print('left/right success', dict(counts), 'median abs obj gap', median(gaps),
          'obj gap >1e-3', sum(v > 1e-3 for v in gaps),
          'max abs steer gap', max(abs(a['u'][1] - b['u'][1]) for a, b in both))
    print('right wins', sorted(k for k in left if not success(left[k]) and success(right[k])))
    print('left wins', sorted(k for k in left if success(left[k]) and not success(right[k])))


def forward():
    table = {}
    for name, methods in [('paired', ('reduced', 'gn')), ('scaled', ('reduced',))]:
        data = load(name)
        assert len(data) == 360 * len(methods)
        for m in methods:
            for ls in MODES:
                rows = [r for r in data if r['method'] == m and r['ls'] == ls]
                assert len(rows) == 180
                table[name, m, ls] = {key(r): r for r in rows}
                for group, subset in [('all', rows), ('cold', [r for r in rows if not r['warm']]),
                                      ('warm', [r for r in rows if r['warm']])]:
                    print(name, m, ls, group, stats(subset))
            a, b = (table[name, m, ls] for ls in MODES)
            compare(a, b)
            for flag in (False, True):
                keys = [k for k in a if bool(a[k]['eligible']) == flag]
                print('eligible', flag, len(keys), 'calls', *(mean(d[k]['calls'] for k in keys) for d in (a,b)))
                if not flag:
                    assert all(a[k]['status'] == b[k]['status'] and a[k]['u'] == b[k]['u'] for k in keys)
    print('reduced vs GN (active)')
    compare(table['paired', 'reduced', 'active'], table['paired', 'gn', 'active'])
    print('1 vs 10 (active)')
    compare(table['paired', 'reduced', 'active'], table['scaled', 'reduced', 'active'])
    return table


def drive(prefix=''):
    print("Closed loop, QP scale", 10 if prefix else 1)
    for ls in MODES:
        all_rows, rates = [], []
        for seed in range(203, 208):
            rows = load(f'{prefix}{ls}_{seed}')
            assert [r['frame'] for r in rows] == list(range(len(rows)))
            end = rows[-1]
            assert len(rows) == 500 or any(end[k] for k in ('out', 'arrive', 'crash')), (ls,seed)
            rates.append(mean(map(success, rows)))
            all_rows.extend(rows)
            print(ls, seed, stats(rows), 'progress', round(end['progress'],4),
                  [k for k in ('arrive','out','crash') if end[k]])
        print(ls, 'pooled', stats(all_rows), 'mean per seed %', round(mean(rates)*100, 3))


def trace_check():
    rows = load('trace_scale10_active_204')
    ref = load('scale10_active_204')
    assert len(rows) == len(ref)
    assert all(all(a[k] == b[k] for k in ('u', 'status', 'progress', 'crash', 'out'))
               for a, b in zip(rows, ref))
    relaxed = [r for r in rows if max(r['slack_max'][:3]) > 1e-4]
    print('seed 204 scaled active', len(rows), 'converged', sum(map(success, rows)),
          'first frame with vehicle slack >1e-4', relaxed[0]['frame'] if relaxed else None,
          'peak vehicle slack', max(max(r['slack_max'][:3]) for r in rows),
          'last min vehicle h0', min(rows[-1]['h0'][:3]))


def gpu(table):
    rows = load('batch_0') + load('batch_0_18')
    assert len(rows) == 72
    for ls in MODES:
        batches = [r for r in rows if r['ls'] == ls]
        assert all(r['max_kkt'] is None or r['max_kkt'] < 1.e-3 for r in batches)
        gpu_status = {tuple(k): s for r in batches for k, s in zip(r['keys'], r['status'])}
        cpu = table['paired', 'reduced', ls]
        assert gpu_status.keys() == cpu.keys() and len(batches) == 36
        print('GPU', ls, Counter(gpu_status.values()), 'mean calls', mean(r['calls'] for r in batches),
              'mean seconds', mean(r['seconds'] for r in batches),
              'different status from CPU', sum(cpu[k]['status'] != v for k,v in gpu_status.items()))


def rel(r, name):
    a, b = r['jac'][name], r['jac']['fd_half']
    norm = sum(v * v for row in b for v in row)
    err = sum((a[i][j] - b[i][j])**2 for i in range(2) for j in range(2))
    return sqrt(err) / max(sqrt(norm), 1e-8)


def sensitivity(rows):
    valid = [r for r in rows if 'jac' in r]
    print('valid', len(valid), 'active CBF', sum(a['active_cbfs'] > 0 for a in valid),
          'indefinite full H', sum(a['min_full'] < -1e-8 for a in valid))
    print('max KKT', max(r['kkt'] for r in valid), 'max polish du', max(r['polish_du'] for r in valid))
    print('skipped', [r for r in rows if 'skip' in r])
    print('group n method median max relative error vs FD at h=5e-5')
    for label, group in [('all', valid), ('unclipped', [r for r in valid if r['gap'] <= 1e-7]),
                         ('clipped', [r for r in valid if r['gap'] > 1e-7])]:
        for m in ('fd', 'exact', 'gn', 'reduced', 'reg', 'implicit'):
            err = [rel(r, m) for r in group]
            if err: print(label, len(group), m, '%.4g' % median(err), '%.4g' % max(err))
    for a in sorted(valid, key=lambda r: rel(r, 'implicit'), reverse=True)[:5]:
        print(key(a), 'active', a['active_cbfs'], 'gap %.3g' % a['gap'], 'errors',
              *['%.3g' % rel(a, m) for m in ('exact', 'reduced', 'implicit')])
    return {key(r) for r in rows}


if __name__ == '__main__':
    table = forward()
    gpu(table)
    drive()
    drive('scale10_')
    trace_check()
    assert len(sensitivity(load('sensitivity'))) == 45
