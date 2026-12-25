for seed in {211..220}; do
 python -u stress.py "$seed" >data/s"$seed".log 2>&1 &
done
wait
