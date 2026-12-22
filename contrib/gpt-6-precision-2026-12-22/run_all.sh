#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results
cmp PAIR_PLAN.md results/pair_as_registered.txt
cmp EXCHANGE_PLAN.md results/exchange_as_registered.md
cmp MESH_PLAN.md results/mesh_plan_as_registered.md
cmp WEIGHTS_PLAN.md results/weights_plan_as_registered.md
cmp BUS_PLAN.md results/bus_as_registered.txt
cmp ADDENDUM.md results/addendum_as_registered.md
for test in pair phase_fractions motion scan weights mesh bus exchange extra_controls; do
    log=$test
    if [[ "$test" == phase_fractions ]]; then log=fractions; fi
    if [[ "$test" == extra_controls ]]; then log=extra; fi
    python3 -B "$test.py" > "results/$log.txt"
    echo "Completed $test"
done
echo "Implementation checks completed. See REPORT.md for hypotheses that failed."
