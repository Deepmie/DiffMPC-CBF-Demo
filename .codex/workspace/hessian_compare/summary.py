"""Aggregate matched frames, never count an unchecked last step as a success."""
import json
from statistics import mean, median
from math import sqrt


def key(r):
    return (r['seed'], r['frame'], r['warm'])


def load(kind):
    return [
        json.loads(line) for tag in ('', '_late') for line in open('results/' + kind + tag + '.jsonl')
    ]


def forward(rows):
    print("group method success/total calls_mean calls_median calls<=20_and_success")
    for tag, pred in [('base', lambda a: a['warm'] or a['frame'] <= 30),
                      ('late', lambda a: not a['warm'] and a['frame'] > 30),
                      ('warm', lambda a: a['warm']), ('cold', lambda a: not a['warm']),
                      ('all', lambda a: True)]:
        for method in ('reduced', 'gn'):
            group = [a for a in rows if a['method'] == method and pred(a)]
            if not group: continue
            ok = [a for a in group if a['status'] == 1]
            assert all(max(a['kkt']) < 1e-3 for a in ok)
            calls = [a['calls'] for a in group]
            print(tag, method, f"{len(ok)}/{len(group)}", round(mean(calls), 3), median(calls),
                  sum(a['calls'] <= 20 for a in ok))
    print('Failures (seed, frame, cache), method, status',
          [(key(a), a['method'], a['status']) for a in rows if a['status'] != 1])
    data = {(key(r), r['method']): r for r in rows}
    assert len(data) == len(rows)
    pairs = [(a, data[key(a), 'gn']) for a in rows
             if a['method'] == 'reduced' and (key(a), 'gn') in data]
    ok = [(a, b) for a, b in pairs if a['status'] == b['status'] == 1]
    print("reduced fewer calls, tie, more calls in pairs", sum(a['calls'] < b['calls']
                                                               for a, b in pairs),
          sum(a['calls'] == b['calls'] for a, b in pairs),
          sum(a['calls'] > b['calls'] for a, b in pairs))
    print('Both converged', len(ok))
    for name, func in [('objective', lambda a: a['obj']), ('a0', lambda a: a['u'][0]),
                       ('steer0', lambda a: a['u'][1])]:
        gap = [abs(func(a) - func(b)) for a, b in ok]
        print(name, 'abs diff median, max', median(gap), max(gap))
    for a, b in ok:
        if abs(a['obj'] - b['obj']) > 1e-3:
            print('Different objectives', key(a), a['obj'], b['obj'])
    return {key(r) for r in rows if r['method'] == 'reduced'}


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
    a = forward(load('forward'))
    b = sensitivity(load('sensitivity'))
    assert len(a) == 45 and a == b and len(load('forward')) == 90 and len(load('sensitivity')) == 45
