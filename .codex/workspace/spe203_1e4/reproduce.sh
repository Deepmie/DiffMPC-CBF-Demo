#!/bin/bash
# Run in the workspace copy. This regenerates the diagnostic output in this directory.
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check --quiet inputs.sha256 assets.sha256
mkdir -p log/ct-br-spe/eval
bash trials.sh
CUDA_VISIBLE_DEVICES=0 python -u qp_check.py >qp_check.log 2>&1 & c=$!
CUDA_VISIBLE_DEVICES=1 python -u qp_ablate.py >qp_ablate.log 2>&1 & a=$!
CUDA_VISIBLE_DEVICES=3 UPDATE=1 LR=1e-5 python -u rescale.py 199 warm_scaled 1000 >warm_scaled.log 2>&1 & w=$!
CUDA_VISIBLE_DEVICES=2 python -u rescale.py new cold_scaled 1000 >cold_scaled.log 2>&1 & s=$!
wait "$c"
wait "$a"
wait "$w"
wait "$s"
CUDA_VISIBLE_DEVICES=3 python -u run.py cold.pt cold1 >cold1.log 2>&1 & p=$!
CUDA_VISIBLE_DEVICES=1 ROAD_MARGIN=0.30 python -u rescale.py 199 warm_scaled_m30 1000 >warm_scaled_m30.log 2>&1
wait "$p"
python metrics.py >metrics.log
python summarize.py >summary.log
python compare_video.py >video.log
cat summary.log video.log
