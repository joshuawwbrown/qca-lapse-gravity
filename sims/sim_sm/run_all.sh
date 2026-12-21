#!/bin/bash
# State-machine round (plans/statemachine_plan.md, "Version 2 after Fable critique"; order 4, 2, 5, 1, 3).
# Nothing outside this folder is modified (results/md5_after_check.txt verifies the earlier folders that are read).
#   sm_thresholds.py  expectations and limits, written before the first run (results/thresholds_written.txt)
#   sm_inputs.py      measured and stored numbers, each marked looked up / recalled / stored, with source
#   sm_engine.py      cell state machine in the amplitude basis (exact, 1D, few packets): timer, demand, coin variants
#   sm_walk.py        1D coin walk (stay amplitude) for wave packets;  sm_flow.py  pure flow layer (lattice and radial)
#   t4_quantum.py  t2_flow.py  t5_core.py  t1_kinematics.py  t3_bounds.py   the five tests -> results/t*.txt, t*.json
#   make_plots.py     plots/sm_*.png;   critique_scratch/  copy of the critique's scratch (/tmp/critique_sm)
#   results/t*_firstrun.*  logs of first runs that were followed by a correction or a post-hoc addition (kept, not regenerated)
set -e
cd "$(dirname "$0")"
date -u +%FT%TZ > results/run_all_started.txt
: > results/timing.txt
for s in t4_quantum.py t2_flow.py t5_core.py t1_kinematics.py t3_bounds.py; do
  t0=$(date +%s.%N)
  python3 $s > results/${s%.py}_stdout.log 2>&1
  echo "$s $(echo "$(date +%s.%N) - $t0" | bc -l | xargs printf '%.1f') s" >> results/timing.txt
done
python3 make_plots.py > results/plots_stdout.log 2>&1
(cd .. && md5sum -c sim_sm/results/md5_before.txt > sim_sm/results/md5_after_check.txt 2>&1) || true
date -u +%FT%TZ > results/run_all_finished.txt
