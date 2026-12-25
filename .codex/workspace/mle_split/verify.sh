set -eu
CUDA_VISIBLE_DEVICES=1 python -u verify_conflict.py joint masked >verify_joint.log 2>&1 & job=$!
CUDA_VISIBLE_DEVICES=2 python -u verify_conflict.py split >verify_split.log 2>&1
wait "$job"
while ! test -s guarded/update5.pt; do sleep 2; done
CUDA_VISIBLE_DEVICES=1 python -u verify_conflict.py guarded >verify_guarded.log 2>&1
