#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p runs
run=$(mktemp -d -p runs 'train.XXXXXXXX')
echo "Logging to $PWD/$run"
cd "$run"
uv run --no-sync python -u -m bench 2>&1 | tee output
