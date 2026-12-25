set -eu
CUDA_VISIBLE_DEVICES=1 python -u train.py joint >joint.log 2>&1 & j=$!
CUDA_VISIBLE_DEVICES=2 python -u train.py split >split.log 2>&1 & s=$!
CUDA_VISIBLE_DEVICES=3 python -u train.py masked >masked.log 2>&1 & m=$!
wait "$j"; wait "$s"; wait "$m"
