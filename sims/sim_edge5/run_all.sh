#!/bin/sh
# sim_edge5: why burns moved the item-8 gravimeter fringe; sim_quantum edge-record fix and suite reruns.
# Every driver is resumable (rows already in results/*.json are skipped).  Keep each call under ~10 min of wall time:
# the VM this was run on was restarted once in mid-run and killed everything in the background.
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -Wall -fopenmp -shared -fPIC -o libwalk5.so walk5.c -lm
OMP_NUM_THREADS=2 python3 run_dm.py 1  > results/dm_stage1.log 2>&1      # registered ring, large rings, order, interval, scans
OMP_NUM_THREADS=2 python3 run_dm.py p  > results/dm_stage_p.log 2>&1     # refinement s = 0.5, 0.75, 1.5 and the remaining scans
OMP_NUM_THREADS=2 python3 run_dm.py h  > results/dm_stage_h.log 2>&1     # half kick, half gradient
python3 run_slice.py > results/slice_all.log 2>&1                        # exact slice solver: cause, order, strength, kernel, vscan, scale, pert
python3 check_edge_fix.py before > /dev/null && python3 check_edge_fix.py after > /dev/null
./rerun_suites.sh                                                        # sim_quantum run_tests + run_cost, sim_burns run_burn_tests + B3b (about 50 min on 2 cores)
python3 compare_suites.py > results/compare_stdout.log 2>&1
python3 analyze.py > results/analyze_stdout.log 2>&1
python3 make_plots.py > results/plots_stdout.log 2>&1
(cd .. && md5sum -c sim_edge5/results/md5_before.txt > sim_edge5/results/md5_after_check.txt 2>&1) || true
