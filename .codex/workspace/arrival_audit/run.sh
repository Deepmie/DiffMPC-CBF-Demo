export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
launch_replay(){
 CUDA_VISIBLE_DEVICES="$1" ../../../.venv/bin/python -u replay.py "${@:2}" > "$1.log" 2>&1
}
launch_replay 0 spe safe_arrive_0 epoch_11 &
launch_replay 1 spe safe_arrive_1 epoch_123 &
launch_replay 2 mle best_training &
launch_replay 3 mle epoch_199 &
wait
