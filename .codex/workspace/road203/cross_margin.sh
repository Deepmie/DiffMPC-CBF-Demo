#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=1 ROAD_MARGIN=.15 SCENE=202 python -u run.py 199 margin202 >margin202.log 2>&1 & a=$!
CUDA_VISIBLE_DEVICES=0 ROAD_MARGIN=.15 SCENE=204 python -u run.py 199 margin204 >margin204.log 2>&1 & b=$!
wait "$a"
wait "$b"
