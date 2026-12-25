#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=2 BETA_GAIN=.34 SCENE=202 python -u run.py 199 pos202 >pos202.log 2>&1 & a=$!
CUDA_VISIBLE_DEVICES=3 BETA_GAIN=.34 SCENE=204 python -u run.py 199 pos204 >pos204.log 2>&1 & b=$!
wait "$a"
wait "$b"
