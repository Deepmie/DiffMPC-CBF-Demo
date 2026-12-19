set -eu
while ! rg -q '^FINISHED' history_sweep.log; do sleep 2; done
HISTORY=4 FORK=1 VARIANT=historic bash run.sh sweep.py a__epoch_99,a__in_0.1,a__in_0.2,a__in_0.3,a__in_0.4,a__in_0.5,a__in_0.6,a__in_0.7,a__in_0.8,a__in_0.9,a__ckpt_bst,a__latest >a.log 2>&1
