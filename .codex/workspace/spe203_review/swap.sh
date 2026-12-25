export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
runner(){
 CUDA_VISIBLE_DEVICES="$1" ../../../.venv/bin/python -u replay.py "$2" "$3" > "$3.log" 2>&1
}
COST_EPOCH=95 runner 0 199 cost95gamma199 &
COST_EPOCH=199 runner 1 95 cost199gamma95 &
wait
