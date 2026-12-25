#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$1" in
residual) export AUGMENT=action.pt ;;
multi) export AUGMENT=multi.pt ;;
base) unset AUGMENT ;;
*) exit 2 ;;
esac
CUDA_VISIBLE_DEVICES=1 SCENE=205 python -u closed.py "$1_205" >"$1_205.log" 2>&1 & a=$!
CUDA_VISIBLE_DEVICES=2 SCENE=206 python -u closed.py "$1_206" >"$1_206.log" 2>&1 & b=$!
wait "$a"
wait "$b"
