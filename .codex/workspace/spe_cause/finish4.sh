set -eu
while ! test -f replay4/vehicle.pt; do sleep 3; done
bash run.sh adam.py replay4 > check_adam.log 2>&1
HISTORY=4 FORK=1 VARIANT=replay4 bash run.sh sweep.py u__full,u__C,u__V,u__R,u__tracking,u__safety,u__momentum,u__no_m,u__nohistory,u__out_0.01,u__out_0.05,u__out_0.1,u__out_0.25,u__out_0.5,u__out_0.75 >u.log 2>&1
