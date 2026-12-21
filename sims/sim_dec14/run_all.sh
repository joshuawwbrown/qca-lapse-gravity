#!/bin/bash
# Dec 14 round (plans/round_dec14_plan.md, version 2; order 2, 1, 3, 5, 4).  Nothing outside this folder is modified.
#   d14_thresholds.py   expectations and limits, written before the first run (results/thresholds_written.txt)
#   d14_inputs.py       measured and stored numbers, each marked looked up / recalled / copied, with source
#   blocking_engine.py  test 2: blocking rules on the board engine;  jam_automaton.py: classical jams and deadlocks
#   run_t2.py  t1_blips.py  t3_truezero.py  t5_parity.py  t4_corepull.py   the five tests -> results/t*.txt, t*.json
#   make_plots.py       plots/d14_*.png;   critique_scratch/  copies of the critique's scratch checks (/tmp/critique)
set -e
cd "$(dirname "$0")"
date -u +%FT%TZ > results/run_all_started.txt
for s in run_t2.py t1_blips.py t3_truezero.py t5_parity.py t4_corepull.py; do
  t0=$(date +%s.%N)
  python3 $s > results/${s%.py}_stdout.log 2>&1
  echo "$s $(echo "$(date +%s.%N) - $t0" | bc -l | xargs printf '%.1f') s" >> results/timing.txt
done
python3 make_plots.py > results/plots_stdout.log 2>&1
(cd .. && md5sum -c sim_dec14/results/md5_before.txt > sim_dec14/results/md5_after_check.txt 2>&1) || true
date -u +%FT%TZ > results/run_all_finished.txt
