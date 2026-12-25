#!/bin/bash
# Regenerates local results only. Requires two accessible GPUs by default.
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check --quiet inputs.sha256 assets.sha256
python frames.py
python align.py
git -C ../../.. apply --check .codex/workspace/mle10/aligned.patch
CUDA_VISIBLE_DEVICES=0 python -u smoke.py >smoke.log 2>&1
CUDA_VISIBLE_DEVICES=0 TAG=base python -u -m mle.trace >base.log 2>&1 & a=$!
CUDA_VISIBLE_DEVICES=1 TAG=slow python -u -m mle.slow >slow.log 2>&1 & b=$!
wait "$a"
wait "$b"
python boundary.py
python -u query_test.py >query_test.log 2>&1
CUDA_VISIBLE_DEVICES=0 python -u endpoint.py >endpoint.log 2>&1
bash summaries.sh
