export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-sync python -u -m metadrive_parallel.main > run.log 2>&1
