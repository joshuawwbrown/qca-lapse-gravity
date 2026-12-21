#!/bin/bash
# Plan L: does a bound composite fall like a single particle?  (plans/composite_plan.md, "Version 2 after Fable critique")
# Nothing outside this folder is modified (results/md5_after_check.txt verifies the earlier folders).
#   l_thresholds.py  expectations and limits, written before the first run (results/thresholds_written.txt)
#   l_common.py      Report helper;   l_pair.py  two-walker operators (worlds coin, A, S, S2), sparse bound-state solver, band derivatives
#   l1_bands.py      gravity off; coin world; world A; post-hoc box, identity and m/U scans      -> results/l1.txt
#   l2_stay.py S     world S (mover-preserving stay-amplitude hop, partner band at pi)           -> results/l2.txt
#   l2_stay.py S2    POST-HOC variant (partner band at 2 pi/3)                                    -> results/l2b.txt
#   l3_wave.py       one wave cross-check in the coin world (pair.c -> libpair.so)               -> results/l3.txt
#   l4_bounds.py     Eotvos-style difference and MICROSCOPE arithmetic (reads l1.json)           -> results/l4.txt
#   l2_flags_check.py  POST-HOC: flag content of world S bound states                         -> results/l2_flags_check.txt
#   make_plots.py    plots/composite_*.png;   critique_scratch/  the critique's scratch (untouched)
#   results/*firstrun*, *_firstdraft_*  logs of runs that were followed by a correction or a post-hoc addition (kept, not regenerated)
set -e
cd "$(dirname "$0")"
gcc -O2 -shared -fPIC -o libpair.so pair.c
date -u +%FT%TZ > results/run_all_started.txt
: > results/timing.txt
run() { local t0=$(date +%s.%N); python3 "$@" > results/$3_stdout.log 2>&1 || true; echo "$1 $2 $(echo "$(date +%s.%N) - $t0" | bc -l | xargs printf '%.1f') s" >> results/timing.txt; }
run l2_stay.py S l2 &                        # second core
run l1_bands.py - l1; run l4_bounds.py - l4; run l3_wave.py - l3; run l2_stay.py S2 l2b
wait
python3 l2_flags_check.py > results/l2_flags_check.txt 2>&1
python3 make_plots.py > results/plots_stdout.log 2>&1
(cd .. && md5sum -c sim_composite/results/md5_before.txt > sim_composite/results/md5_after_check.txt 2>&1) || true
date -u +%FT%TZ > results/run_all_finished.txt
