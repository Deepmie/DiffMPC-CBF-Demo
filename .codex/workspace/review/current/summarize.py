"""Summarize synchronized timings and per-environment solver statuses."""
from ast import literal_eval
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median
import sys


def summarize(path):
    elapsed, counts, status = [], [], Counter()
    wall = None
    for line in Path(path).read_text().splitlines():
        if line.startswith('solve '):
            _, seconds, attempts, codes = line.split(maxsplit=3)
            elapsed.append(float(seconds))
            counts.append(int(attempts))
            status.update(literal_eval(codes))
        if line.startswith('wall '):
            wall = float(line.split()[1])
    if not elapsed:
        raise ValueError(f'No solver measurements in {path}')
    print(path, 'steps', len(elapsed), 'status', dict(status), 'wall', wall)
    print('forward seconds', round(sum(elapsed), 3), 'median', median(elapsed),
          'p95', sorted(elapsed)[ceil(.95 * len(elapsed)) - 1], 'max', max(elapsed))
    print('first three seconds', round(sum(elapsed[:3]), 4),
          'median attempts', median(counts), 'max attempts', max(counts))


if __name__ == '__main__':
    for path in sys.argv[1:]:
        summarize(path)
