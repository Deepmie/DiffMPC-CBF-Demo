#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PATH="$PWD/../../../.venv/bin:$PATH"
python -m unittest -v test_fixes >tests.log 2>&1
python -u original.py 199 original >original.log 2>&1
python -u replay.py 199 fixed >fixed.log 2>&1
python -u compare.py original >compare_original.log 2>&1
python -u compare.py fixed >compare_fixed.log 2>&1
python -u probe.py >straight.log 2>&1
python -u witness.py >witness.log 2>&1
python -u apply_plan.py >apply_plan.log 2>&1
python -u brake.py >brake.log 2>&1
python contact.py
