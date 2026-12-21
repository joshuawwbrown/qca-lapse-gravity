#!/bin/bash
# Plan K: gravity read from T outflow (plans/outflow_plan.md, "Version 2 after Fable critique", minimal run K1-K5).
# Nothing outside this folder is modified (results/md5_after_check.txt verifies the earlier folders).
#   k_thresholds.py   expectations and limits, written before the first run (results/thresholds_written.txt)
#   k_common.py       Report helper;   k_walk.py  1D walk, rule A staggered coin, packet-bundled lattice eikonal
#   k_flow.py         frictionless flow layer: radial run (copied from sim_sm) and 3D lattice with scripted branches
#   k1_walk.py        five ways of applying the tilt, three masses, two speeds          -> results/k1.txt
#   k2_radial.py      clock readings: signed, rectified, current-read, no level term    -> results/k2.txt
#   k3_rays.py        light for three tilt weights (+1 extra) and the perihelion rerun   -> results/k3.txt
#   k4_composite.py   two-body bound pair (twobody.c -> libtwobody.so)                   -> results/k4.txt
#   k5_branch.py      branch-U mismatch on the 3D flow lattice                           -> results/k5.txt
#   make_plots.py     plots/outflow_k*.png;   critique_scratch/chk.py  copy of the critique's scratch
#   results/*_firstrun*  logs of runs that were followed by a correction or a post-hoc addition (kept, not regenerated)
set -e
cd "$(dirname "$0")"
gcc -O2 -shared -fPIC -o libtwobody.so twobody.c
date -u +%FT%TZ > results/run_all_started.txt
: > results/timing.txt
run() { local t0=$(date +%s.%N); python3 $1 > results/${1%.py}_stdout.log 2>&1; echo "$1 $(echo "$(date +%s.%N) - $t0" | bc -l | xargs printf '%.1f') s" >> results/timing.txt; }
run k4_composite.py &                       # second core
run k1_walk.py; run k2_radial.py; run k3_rays.py; run k5_branch.py
wait
python3 make_plots.py > results/plots_stdout.log 2>&1
(cd .. && md5sum -c sim_outflow/results/md5_before.txt > sim_outflow/results/md5_after_check.txt 2>&1) || true
date -u +%FT%TZ > results/run_all_finished.txt
