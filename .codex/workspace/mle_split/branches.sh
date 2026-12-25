set -eu
launch_branch() {
    while ! test -s "$1/update5.pt"; do sleep 2; done
    sleep 2
    CUDA_VISIBLE_DEVICES="$2" python -u branch.py "$1" >"branch_$1.log" 2>&1
}
launch_branch joint 1 & j=$!
launch_branch split 2 & s=$!
launch_branch masked 3 & m=$!
wait "$j"; wait "$s"; wait "$m"
