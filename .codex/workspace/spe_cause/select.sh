set -eu
while ! rg -q '^FINISHED' history_sweep.log; do sleep 1; done
n=$(awk '/^pert[0-9]+ [0-9]+ .* False False True$/{print substr($1,5);exit}' history_sweep.log)
test -n "$n"
echo "$n" > choice
mkdir -p success
cp -r metadrive_parallel diffmpc_cbf_cp audit.py grad.py run.sh safe_arrive.pt ckpt_bst.pt base.jsonl success/
cp single.sh success/
cd success
sed -i 's#../../../.venv#../../../../.venv#g' run.sh
bash single.sh match "$n"
