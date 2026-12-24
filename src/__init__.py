import os

# The solver works on many small matrices, for which threads of the linear algebra library cost
# far more time than they save. This has an effect only if numpy is not loaded yet.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")
