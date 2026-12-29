export PYTHONPATH="$PWD/../../../thirdparty/metadrive"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# All unchanged solver files match the tracked reduced baseline byte for byte.
if [ ! -f diffmpc_cbf_cp/__init__.py ]; then
    cp -Rn ../dy_convergence/diffmpc_cbf_cp/. diffmpc_cbf_cp/
fi
