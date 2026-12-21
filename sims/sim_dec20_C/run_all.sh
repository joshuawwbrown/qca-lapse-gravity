#!/bin/sh
# Items C1 and D of plans/round_dec20_plan.md (V2).  Rebuilds the kernels and reproduces every number and plot from scratch.
# About 20 core-minutes (10 minutes on 2 cores).  Needs gcc, numpy, scipy, matplotlib.  Files named *_firstrun.* and walk_runs_first/ are kept, not regenerated.
set -e
cd "$(dirname "$0")"
mkdir -p results plots
gcc -O3 -march=native -shared -fPIC -o libwalk2d.so walk2d.c -lm
gcc -O3 -march=native -fcx-limited-range -shared -fPIC -o libsplice.so splice.c
python3 c_thresholds.py                                   # prints the registration stamp (kept if present)
rm -rf results/walk_runs results/sigma_runs
python3 c1_band.py > results/c1_band_stdout.log
python3 c1_rays.py > results/c1_rays_stdout.log
(python3 c1_walk.py 0 > results/walk_worker0.log 2>&1 & python3 c1_walk.py 1 > results/walk_worker1.log 2>&1 & wait)
python3 c1_walk_report.py > results/c1_walk_stdout.log
(python3 c1_sigma.py 0 > results/sigma_worker0.log 2>&1 & python3 c1_sigma.py 1 > results/sigma_worker1.log 2>&1 & wait)
python3 c1_sigma_report.py > results/c1_sigma_stdout.log
python3 c1_pair.py > results/c1_pair_stdout.log
python3 d_move.py > results/d_move_stdout.log
python3 make_plots.py > results/plots_stdout.log
tail -n 1 results/c1_band.txt results/c1_rays.txt results/c1_walk.txt results/c1_sigma.txt results/c1_pair.txt results/d_move.txt
date -u +"run_all finished %Y-%m-%dT%H:%M:%SZ" > results/run_all_finished.txt
