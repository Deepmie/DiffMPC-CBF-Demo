import json, glob, numpy as np, collections, sys


def read(f):
    with open(f + '.jsonl') as src:
        return [json.loads(l) for l in src if l.endswith('\n')]


def psi(r):
    b = np.array(r['b'])
    g = np.array(r['g'])
    p = b[1:] - (1 - g[:, :, 0]) * b[:-1]
    q = p[1:] - (1 - g[:-1, :, 1]) * p[:-1]
    return p, q


if __name__ == '__main__':
    for f in sys.argv[1:]:
        d = read(f)
        print(f, len(d), collections.Counter(x['status'] for x in d))
        for r in d:
            if r['k'] in (80, 100, 110, 120, 140, 160, 180, 199) or not r['valid'] or r == d[-1]:
                p, q = psi(r)
                print(r['k'], r['status'], round(r['x'][3], 3), np.round(r['z'][0][4:6], 3),
                      np.round(p[0], 3), np.round(q[0], 3))
