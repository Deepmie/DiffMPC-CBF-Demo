#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=$1
run() { python -u run.py "$1" "$2" > "$2.log" 2>&1; }
case "$1" in
0) UPDATE=1 run 199 warm && UPDATE=1 run warm.pt warm1 ;;
1) UPDATE=1 run new cold && UPDATE=1 run cold.pt cold1 ;;
2) RHO=10 run 199 low && SCENE=202 run 199 s202 ;;
3) SMALL=1 run 199 small && SCENE=204 run 199 s204 ;;
esac
