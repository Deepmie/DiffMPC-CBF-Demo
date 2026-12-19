#!/usr/bin/env bash
# Run from ctbr_trials. Separate files from the archived sweep.
set -euo pipefail
mkdir -p rerun
export SEEDS=201,202,203,204,205 LIMIT=1000
OUT=rerun/base bash panel.sh
OUT=rerun/speed7 SPEED=7 bash panel.sh
OUT=rerun/first FIRST=1 bash panel.sh
OUT=rerun/adaptive REF=both bash panel.sh
OUT=rerun/calibrated REF=both CALIBRATE=1 bash panel.sh
OUT=rerun/limits AMAX=2.65 CALIBRATE=1 bash panel.sh
OUT=rerun/box BOX=1 SEEDS=201,202,203 bash panel.sh
OUT=rerun/penalty FIRST=1 PENALTY=40 SEEDS=202 bash panel.sh
OUT=rerun/newbase SEEDS=206,207,208 bash panel.sh
OUT=rerun/newfirst SEEDS=206,207,208 FIRST=1 bash panel.sh
OUT=rerun/road SEEDS=201,202,203,204,205,206,207,208 ROAD=.30 bash panel.sh
(cd rerun && uv run --no-sync python -B ../summarize.py *.jsonl)
