export PYTHONPATH="$PWD/../../../thirdparty/metadrive"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# Only dmcf_adad.py differs from the solver checkout.
if [ ! -f diffmpc_cbf_cp/__init__.py ]; then
    cp -Rn ../../../src/diffmpc_cbf/. diffmpc_cbf_cp/
fi
