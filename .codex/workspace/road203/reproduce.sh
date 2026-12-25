#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check --quiet inputs.sha256 assets.sha256 history.sha256
python -u contact.py >contact.log 2>&1
python -u replay.py >replay.log 2>&1
python fixed.py
bash experiments.sh
bash cross.sh & pid=$!
bash cross_margin.sh
wait "$pid"
python compare.py
python report.py
