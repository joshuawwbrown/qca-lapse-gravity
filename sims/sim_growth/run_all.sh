#!/bin/bash
# Rebuild and rerun everything (about 25 minutes on 2 cores).  Finished Part 1 runs are skipped; delete out/part1 to redo them.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out plots
CFLAGS="-O3 -march=native -Wall"
gcc $CFLAGS -o part1/pachner part1/pachner.c -lm
gcc $CFLAGS -o part1/gsplit  part1/gsplit.c  -lm
gcc $CFLAGS -o part1/measure part1/measure.c -lm
gcc $CFLAGS -o part2/chain   part2/chain.c   -lm
( cd part1 && [ -f ../out/start_tets.bin ] || python3 init.py ../out )
( cd part1 && python3 explore_variants.py > ../out/explore.log )              # small scan used to pick the variant
( cd part1 && python3 run_part1.py && python3 analyse_part1.py > ../out/part1_analysis.log )
( cd part2 && python3 run_part2.py > ../out/part2.log && python3 crosscheck_leapfrog.py > ../out/part2_crosscheck.log && python3 analyse_part2.py > ../out/part2_analysis.log )
( cd part3 && python3 cosmo.py > ../out/part3.log )
rm -rf out/snap out/chain_tmp
