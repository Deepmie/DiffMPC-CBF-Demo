import json, sys
import numpy as np


def load(name):
    with open(name + '.jsonl') as f:
        return list(map(json.loads, f))


if __name__ == '__main__':
    for n in sys.argv[1:]:
        rows = load(n)
        if not rows: continue
        last = rows[-1]
        active = [d for d in rows if d.get('planner') and d['planner']['slot'] >= 0]
        print(n, len(rows), round(last['completion'], 3), last['crash'], last['out_of_road'],
              len(active), [a['k'] for a in active[:3]])
        for d in rows[90::8]:
            plan = d.get('planner') or dict(target=10, slot=-1)
            print(d['k'], round(plan['target'], 1), round(d['x'][3], 1), round(d['z'][0][4], 2),
                  round(np.array(d['b'])[1:, :3].min(), 2), d['lane'], d['status'])
