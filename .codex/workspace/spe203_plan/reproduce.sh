#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/../../../.venv/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.mpl"
export BUFFER=2
run_reference() {
    SEED="$1" PLANNER="$2" HEADWAY="$3" python -u replay.py 199 "$4" >"$4.log" 2>&1
}
python -m unittest -v test_reference >tests.log 2>&1
run_reference 203 base 1.5 base
for pair in '1.0 timed' '1.5 timed15'; do
    read -r headway tag <<< "$pair"
    run_reference 203 speed "$headway" "${tag}_speed"
    run_reference 203 position "$headway" "${tag}_position"
    run_reference 203 joint "$headway" "$tag"
done
for seed in 202 204; do
    for mode in base joint; do
        run_reference "$seed" "$mode" 1.5 "s${seed}_${mode}"
    done
done
python refs.py >refs.log 2>&1
python controlled.py >controlled.log 2>&1
python isolate.py >isolate.log 2>&1
python straight.py 22 base 2.5
python straight.py 22 joint 2.5
python straight.py 22 joint 4.5
python straight.py 34 joint 2.5
python stats.py
python plot.py
