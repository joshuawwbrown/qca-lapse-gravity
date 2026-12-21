#!/bin/bash
# Rebuild and rerun everything for Plan C (about 20 minutes on 2 cores, peak memory about 4 GB per job).
# thresholds.json is NOT regenerated: it was written before the runs and is part of the record.
# The Pachner ablation uses Plan A's binary and start files in ../sim_growth.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out plots
CFLAGS="-O3 -march=native -Wall -Wno-misleading-indentation"
gcc $CFLAGS -o grow grow.c -lm
gcc $CFLAGS -o measure measure.c -lm
gcc $CFLAGS -fopenmp -o fronts fronts.c -lm
python3 make_start.py out
python3 selftest.py | tee out/selftest.log         # code checks; stops here if one fails
python3 run_all.py                                 # finished jobs (out/jobs/*.json) are skipped
python3 explore_large_start.py                     # post hoc follow-up (larger random start)
python3 analyse.py > out/analysis.log
python3 plots.py
rm -rf out/snap out/selftest
