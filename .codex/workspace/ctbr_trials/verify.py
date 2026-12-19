from pathlib import Path
import csv
records={}
for f in Path('.').glob('*endings.log'):
 for line in f.read_text().splitlines():
    if not line.startswith('END '):continue
    parts=line.split()
    key=Path(parts[1]).name,parts[2]
    assert key not in records
    records[key]=dict(zip(parts[3::2],parts[4::2]))
with open('summary.csv') as f:
 rows=list(csv.DictReader(f))
for r in rows:
 a=records.pop((r['experiment'],r['seed']))
 assert r['steps']==a['step']
 for k,field in [('arrived','success'),('out','out'),('crash','crash')]:
    assert int(r[k])==(a[field]=='True')
 for key in ('lane','yellow','white','sidewalk','maxspeederr'):
    r['replay_'+key]=a[key]
assert not records
with open('replay.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]))
 w.writeheader()
 w.writerows(rows)
out=[r for r in rows if r['out']=='1']
print(len(rows),len(out),sum(r['replay_yellow']=='True' and r['replay_lane']=='True' for r in out),sum(int(r['steps']) for r in rows))
