#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=3 AUGMENT=multi.pt
for s in 205 206; do
 SCENE="$s" FACTOR=0 python -u closed.py "zero_$s" >"zero_$s.log" 2>&1
done
for s in 205 206; do
 SCENE="$s" FACTOR=0.25 python -u closed.py "partial_$s" >"partial_$s.log" 2>&1
done
