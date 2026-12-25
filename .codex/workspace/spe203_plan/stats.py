from inspect_runs import load
import csv
import numpy as np
from geometry import separating_gap


def first(rows, pred):
    return next((d['k'] for d in rows if pred(d)), None)


def collect(name, seed, mode, H):
    rows = load(name)
    last = rows[-1]
    safe = last['arrive_dest'] and not last['crash'] and not last['out_of_road']
    end = 'arrived' if safe else 'collision' if last[
        'crash'] else 'out' if last['out_of_road'] else 'timeout'
    truck_gap = None
    contact = None
    at118 = None
    if last['contacts']:
        ids = set(last['ids']) & set(last['contacts'][0][:2])
        if ids:
            contact = last['before'][ids.pop()][4]
    if seed == 203:
        base = load('base')
        uid = base[-1]['ids'][0]
        truck, = [i for i, v in rows[95]['before'].items() if v == base[95]['before'][uid]]
        # Independently verify that the hazard was not shifted by the planner.
        assert all(r['before'][truck] == b['before'][uid] for r, b in zip(rows[79:], base[79:]))
        truck_gap = min(
            separating_gap(d['x'], d['before'][truck]) for d in rows[79:171] if truck in d['before'])
        if len(rows) > 118:
            at118 = rows[118]['x'][3]
    return dict(name=name,
                seed=seed,
                mode=mode,
                headway=H,
                end=end,
                steps=len(rows),
                completion=last['completion'],
                unconverged=sum(not r['valid'] for r in rows),
                first_target=first(rows, lambda d: d['planner'] and d['planner']['target'] < 9.999),
                first_brake=first(rows, lambda d: d['z'][0][4] < -.1),
                speed_k118=at118,
                truck_sat_gap_79_170=truck_gap,
                contact_length=contact)


def write(name, rows):
    with open(name + '.csv', 'w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    data = [collect('base', 203, 'base', None)]
    for name, H in [('timed', 1.), ('timed15', 1.5)]:
        for mode in ['speed', 'position', 'joint']:
            data.append(collect(name if mode == 'joint' else name + '_' + mode, 203, mode, H))
    for seed in (202, 204):
        for mode in ('base', 'joint'):
            data.append(collect(f's{seed}_{mode}', seed, mode, 1.5 if mode == 'joint' else None))
    write('rollouts', data)
    detail = []
    for name in ('base', 'timed', 'timed15', 'timed_position', 'timed15_position', 'timed_speed',
                 'timed15_speed'):
        rows = load(name)
        for d in rows:
            pl = d['planner'] or {'target': 10., 'slot': -1}
            b = np.array(d['b'])[1:, :3]
            detail.append(
                dict(run=name,
                     k=d['k'],
                     v=d['x'][3],
                     a=d['z'][0][4],
                     target=pl['target'],
                     vref_end=d['vr'][-1],
                     progress=.1 * sum(d['vr'][:-1]) if name in ['base', 'timed', 'timed15'] else None,
                     hmin=b.min(),
                     road_min=np.array(d['b'])[1:, 3:].min(),
                     status=d['status'],
                     completion=d['completion']))
    write('steps', detail)


if __name__ == '__main__':
    main()
