export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
trial(){
 CUDA_VISIBLE_DEVICES="$1" ../../../.venv/bin/python -u replay.py 199 "$2" > "$2.log" 2>&1
}
WINDOW=90,150,7 trial 0 from90 &
WINDOW=102,150,7 trial 1 from102 &
AREF=2.8 trial 3 acc28 &
wait
