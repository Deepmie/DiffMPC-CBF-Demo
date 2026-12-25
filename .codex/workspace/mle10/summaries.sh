#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python analysis.py base slow >metrics.log
python risk.py base slow >risk.log
python risk_share.py >shares.log
python video_check.py >video.log
python chart.py
python verify.py
python report.py
