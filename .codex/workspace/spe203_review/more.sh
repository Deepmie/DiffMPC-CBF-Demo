export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
trial(){
 CUDA_VISIBLE_DEVICES="$1" ../../../.venv/bin/python -u replay.py 199 "$2" > "$2.log" 2>&1
}
WINDOW=90,150,5 trial 0 from90v5 &
WINDOW=102,150,5 trial 1 from102v5 &
WINDOW=75,150,7 trial 2 from75 &
FIX=1 trial 3 velFix &
wait
