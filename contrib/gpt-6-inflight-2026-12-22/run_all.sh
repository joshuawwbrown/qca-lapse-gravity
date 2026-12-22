#!/usr/bin/env bash
# Under a minute on two CPU cores. Python 3.10+ and NumPy. No random inputs.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
cmp PLAN.md results/packaging_as_registered.md
python3 -B inflight.py | tee results/inflight.txt
