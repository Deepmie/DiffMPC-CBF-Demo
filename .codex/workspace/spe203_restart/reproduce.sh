#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --check --quiet inputs.sha256 assets.sha256
for n in 0 1 2 3; do bash trials.sh "$n" & done
wait
RHO=10 SMALL=1 python -u run.py 199 small_low >small_low.log 2>&1
RHO=300 python -u run.py 199 mid >mid.log 2>&1
ROAD_MARGIN=0.30 python -u run.py 199 road30 >road30.log 2>&1
ROAD_MARGIN=0.30 python -u run.py new road30_cold >road30_cold.log 2>&1
ROAD_MARGIN=0.30 python -u run.py warm.pt road30_shift >road30_shift.log 2>&1
env -u OMP_NUM_THREADS -u OPENBLAS_NUM_THREADS python -u run.py 199 default >default.log 2>&1
python -u -m drive.render >render.log 2>&1
python -u straight.py >straight.log 2>&1
python -u sensitivity.py >sensitivity.log 2>&1
python summarize.py
python -u -m drive.perf-safety >verify.log 2>&1
python -u -c 'from drive.main import main; main(epochs=1)' >verify_training.log 2>&1
python validate.py >validation.log
