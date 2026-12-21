#!/bin/sh
# Round Dec 21 (plans/round_dec21_plan.md, 'Version 2 after Fable critique'): items F1, F2, F3.
# Rebuilds the two C libraries and reproduces every number and plot.  About 14 core-minutes (8 minutes on 2 cores).
# Needs gcc, numpy, scipy, mpmath, matplotlib.  Files named *_firstrun.* / *_secondrun.* and results/run_notes.txt are kept, never regenerated.
set -e
cd "$(dirname "$0")"
mkdir -p results plots
date -u +"run_all started %Y-%m-%dT%H:%M:%SZ" > results/run_all_started.txt
gcc -O3 -march=native -shared -fPIC -o libf3ring.so f3_ring.c -lm
gcc -O3 -march=native -fcx-limited-range -shared -fPIC -o vendor/libsplice.so vendor/splice.c
python3 prereg_f1.py; python3 prereg_f2.py; python3 prereg_f3.py           # print the registration stamps (kept if present)

# F1: mixed-sign weights, then the pair on two cores, then the report
python3 f1_weights.py > results/f1_weights_stdout.log
(python3 f1_pair.py wilson > results/f1_pair_wilson.log 2>&1 &
 (python3 f1_pair.py twisted > results/f1_pair_twisted.log 2>&1; python3 f1_pair.py control > results/f1_pair_control.log 2>&1) &
 wait)
python3 f1_report.py > results/f1_pair_stdout.log

# F2: band of the twisted gadget, cosmic-ray arithmetic
python3 f2_band.py > results/f2_band_stdout.log

# F3: ring (C kernel) on two cores, report, then the 2D mesh
(python3 f3_ring.py run wilson > results/f3_ring_wilson.log 2>&1 &
 (python3 f3_ring.py run twisted > results/f3_ring_twisted.log 2>&1; python3 f3_ring.py run none > results/f3_ring_none.log 2>&1) &
 wait)
python3 f3_ring.py report > results/f3_ring_stdout.log
python3 f3_mesh2d.py > results/f3_mesh2d_stdout.log

python3 make_plots.py > results/plots_stdout.log
tail -n 1 results/f1_weights.txt results/f1_pair.txt results/f2_band.txt results/f3_ring.txt results/f3_mesh2d.txt
date -u +"run_all finished %Y-%m-%dT%H:%M:%SZ" > results/run_all_finished.txt
