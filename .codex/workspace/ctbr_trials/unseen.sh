set -e
export SEEDS=206,207,208 LIMIT=360
OUT=newbase bash panel.sh
OUT=newfirst FIRST=1 bash panel.sh
