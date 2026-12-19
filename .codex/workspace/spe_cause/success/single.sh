set -eu
label=$1
export TAG=$label SEQ=safe_arrive HISTORY=$2
bash run.sh -m metadrive_parallel.experiments.ct_br_spe.main >"$label.log" 2>&1
mkdir -p "$label"
cp full.pt gradients.pt momentum.pt tracking.pt no_m.pt nohistory.pt road.pt safety.pt vehicle.pt "$label/"
