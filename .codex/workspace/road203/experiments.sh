#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check --quiet inputs.sha256 assets.sha256
CUDA_VISIBLE_DEVICES=0 ROAD_MARGIN=.15 python -u run.py 199 margin >margin.log 2>&1 & a=$!
CUDA_VISIBLE_DEVICES=1 BETA_GAIN=.34 YAW_SCALE=.55 python -u run.py 199 dyn >dyn.log 2>&1 & b=$!
CUDA_VISIBLE_DEVICES=2 ROAD_MARGIN=.15 BETA_GAIN=.34 YAW_SCALE=.55 python -u run.py 199 both >both.log 2>&1 & c=$!
CUDA_VISIBLE_DEVICES=3 BETA_GAIN=.34 python -u run.py 199 pos >pos.log 2>&1 & d=$!
wait "$a"
wait "$b"
wait "$c"
wait "$d"
