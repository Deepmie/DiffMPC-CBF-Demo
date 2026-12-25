"""Re-evaluate the last step with forecast vs measured car poses."""
import csv
import json
import numpy as np
from geometry import separating_gap


def ellipse(x, y, length, width):
    c, s = np.cos(x[2]), np.sin(x[2])
    dx, dy = np.array([[c, s], [-s, c]]) @ np.subtract(y[:2], x[:2])
    rot = y[2] - x[2]
    cr, sr = np.sqrt(np.square([np.cos(rot), np.sin(rot)]) + .001)
    a = (4.515 + length * cr + width * sr) / 2
    b = (1.852 + length * sr + width * cr) / 2
    return (dx / a)**2 + (dy / b)**2 - 1


if __name__ == '__main__':
    with open('contact.csv', 'w') as f:
        w = csv.writer(f)
        w.writerow(['name', 'k', 'ego', 'truck', 'ellipse', 'sat_gap_m'])
        for name in ['original', 'fixed']:
            with open(name + '.jsonl') as src:
                d = list(map(json.loads, src))[-1]
            t, = set(d['ids']).intersection(d['contacts'][0][:2])
            j = d['ids'].index(t)
            for a, x in [('MPC', d['z'][1]), ('actual', d['actual'])]:
                for b, y in [('forecast', [*d['p'][1][j], d['yaw'][1][j]]), ('actual', d['after'][t])]:
                    dims = (d['length'][j], d['width'][j])
                    h = ellipse(x, y, *dims)
                    if a == 'MPC' and b == 'forecast':
                        np.testing.assert_allclose(h, d['b'][1][j], atol=1e-10)
                    w.writerow([name, d['k'], a, b, h, separating_gap(x, y, *dims)])
