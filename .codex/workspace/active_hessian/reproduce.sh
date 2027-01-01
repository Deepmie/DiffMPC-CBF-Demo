#!/usr/bin/env bash
# Run from the experiment directory. This regenerates results/ in place.
set -eu
source runenv.sh
export PATH="$PWD/../../../.venv/bin:$PATH"
sha256sum --check weights.sha256
python validate.py > results/matrix.txt
python compare.py "${WORKERS:-6}"
python compare.py "${WORKERS:-6}" scaled
python sensitivity.py
for seed in 203 204 205 206 207; do
    python drive.py dynamics "$seed"
    python drive.py active "$seed"
    python drive.py dynamics "$seed" 10
    python drive.py active "$seed" 10
done
python -c 'from drive import drive; drive("active", 204, 10, trace=True)'
python batch.py "${DEVICE:-cuda:0}" 0 0 18
python batch.py "${DEVICE:-cuda:0}" 0 18 36
python summary.py > results/summary.txt
python plot.py
