#!/usr/bin/env bash
# Run from this folder. Rebuild the diagnostics using a single visible GPU.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python_bin=../../../.venv/bin/python
"$python_bin" prepare.py
"$python_bin" curves.py
"$python_bin" -u replay.py spe safe_arrive_0 epoch_11 >0.log 2>&1
"$python_bin" -u replay.py spe safe_arrive_1 epoch_123 >1.log 2>&1
"$python_bin" -u replay.py mle best_training >2.log 2>&1
"$python_bin" -u replay.py mle epoch_199 >3.log 2>&1
for i in 0 1; do
    "$python_bin" -u split.py spe "safe_arrive_$i" >"split$i.log" 2>&1
done
for epoch in 10 122; do
    for fraction in 0.1 0.2; do
        "$python_bin" -u interpolate.py "$epoch" "$fraction"
    done
done
"$python_bin" summarize.py >summary.txt
"$python_bin" prefix.py >prefix.txt
"$python_bin" verify.py >verification.txt
