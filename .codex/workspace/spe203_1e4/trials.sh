#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 UPDATE=1 LR=1e-5 python -u run.py 199 warm >warm.log 2>&1 & w=$!
CUDA_VISIBLE_DEVICES=1 UPDATE=1 python -u run.py new cold >cold.log 2>&1 & c=$!
CUDA_VISIBLE_DEVICES=2 python -u -m drive.render >render.log 2>&1 & r=$!
CUDA_VISIBLE_DEVICES=3 python -u straight.py >straight.log 2>&1 & s=$!

wait "$w"
wait "$c"
wait "$r"
wait "$s"
