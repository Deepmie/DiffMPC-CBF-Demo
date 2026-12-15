from pathlib import Path
from math import isfinite
import re
from ast import literal_eval
from collections import Counter
for d in sorted(Path('runs').glob('train.*')):
    s=(d/'output').read_text()
    if 'parameter_delta' not in s: continue
    loss=re.findall(r'policy: (\S+), dynamic: (\S+)',(d/'log/train.txt').read_text())
    assert all(isfinite(float(v)) for row in loss for v in row)
    statuses=Counter()
    for line in s.splitlines():
        if line.startswith('solve '):
            statuses.update(literal_eval(line.split(maxsplit=3)[3]))
    assert sum(statuses.values())==len(loss)*40
    print(d, 'updates',len(loss), 'statuses',statuses,'last loss',loss[-1])
