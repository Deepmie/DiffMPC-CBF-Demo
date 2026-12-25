export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
runner(){
 CUDA_VISIBLE_DEVICES="$1" ../../../.venv/bin/python -u replay.py "$2" "$3" > "$3.log" 2>&1
}
GRAD=1 runner 0 199 late &
GRAD=1 runner 1 95 best &
SPEED=7 runner 2 199 slow &
SLACK=50 runner 3 199 slack50 &
wait
