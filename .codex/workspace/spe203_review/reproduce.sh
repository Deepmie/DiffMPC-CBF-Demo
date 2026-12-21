#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../../../.venv/bin/python
"$py" prepare.py
"$py" stats.py >stats.txt
"$py" weights.py >weights.txt
"$py" old.py >old.log 2>&1
run_replay(){
    "$py" -u replay.py "$1" "$2" >"$2.log" 2>&1
}
GRAD=1 run_replay 95 best
GRAD=1 run_replay 199 late
"$py" trigger.py >trigger.log 2>&1
SPEED=7 run_replay 199 slow
SLACK=50 run_replay 199 slack50
AREF=2.8 run_replay 199 acc28
FIX=1 run_replay 199 velFix
WINDOW=75,150,7 run_replay 199 from75
WINDOW=90,150,7 run_replay 199 from90
WINDOW=102,150,7 run_replay 199 from102
WINDOW=90,150,5 run_replay 199 from90v5
WINDOW=102,150,5 run_replay 199 from102v5
COST_EPOCH=95 run_replay 199 cost95gamma199
COST_EPOCH=199 run_replay 95 cost199gamma95
"$py" results.py
"$py" plot.py
