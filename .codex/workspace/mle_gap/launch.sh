set -eu
for seed in {201..210}; do
  python -u replay.py "$seed" >"data/$seed.log" 2>&1 &
done
wait
