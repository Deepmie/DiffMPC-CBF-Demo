#!/bin/bash
# Default reuses saved rollouts. 'full' also regenerates the simulation data.
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check --quiet data.sha256
python train.py >train.log
python rollout.py >rollout.log
python verify.py >verify.log
if [[ "${1:-}" == full ]]; then
    sha256sum --check --quiet inputs.sha256
    CUDA_VISIBLE_DEVICES=3 python smoke.py >smoke.log 2>&1
    bash pair.sh base
    bash pair.sh residual
    bash pair.sh multi
    bash control.sh
fi
python eval_models.py --pilot >eval.log
python calibration.py
cat eval.log
