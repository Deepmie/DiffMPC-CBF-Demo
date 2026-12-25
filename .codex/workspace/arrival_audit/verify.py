"""Compare freshly measured closed-loop performance with the training records."""
from pathlib import Path
import csv
import numpy as np

with open('epochs.csv') as f:
    records = {(r['experiment'], int(r['epoch'])): r for r in csv.DictReader(f)}
with open('rollouts.csv') as f:
    runs = list(csv.DictReader(f))
for group, epoch in [('mle',71),('mle',199),('spe',10),('spe',11),('spe',122),('spe',123)]:
    rows = [r for r in runs if r['tag'] == f'{group}{epoch}']
    assert len(rows) == (10 if group=='mle' else 1)
    assert all(r['result']!='unfinished' for r in rows)
    data = records[group, epoch]
    n = np.array([int(r['n']) for r in rows])
    valid = np.array([int(r['valid']) for r in rows])
    measured = dict(
        safe_arrive=np.mean([r['result']=='safe' for r in rows]),
        crash=np.mean([r['result']=='crash' for r in rows]),
        out=np.mean([r['result']=='out' for r in rows]),
        completion=np.mean([float(r['completion']) for r in rows]),
        episode_len=n.mean(),
        sqp_sr=(valid/n).mean(),
        loss=np.average([float(r['total']) for r in rows],weights=valid)
    )
    print(group, epoch)
    for key,value in measured.items():
        original=float(data[key])
        print(f'  {key:15} train={original:.7f} replay={value:.7f} diff={value-original:+.7f}')
for epoch in (10,122):
    assert Path(f'split{epoch}.jsonl').read_bytes()==Path(f'spe{epoch}.jsonl').read_bytes()
