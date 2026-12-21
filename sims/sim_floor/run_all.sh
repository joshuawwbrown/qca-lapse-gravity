#!/bin/bash
# Plan F: is there a q-independent floor in the loss at one mesh seam?  Nothing outside this folder is modified.
#   f_prereg.py    PRE-REGISTRATION (analytic small-q law, design, hypotheses F1-F7); running it only does rule algebra
#   f_rules.py     splice rules (copied from sim_splice);  f_lib.py  frequency-domain seam scattering (exact half-space operators, GMRES + FFT)
#   f_validate.py, f_validate2.py   dense solve and time-domain C stepper (f_tdlib.py = copy of sim_splice/s_lib.py, splice.c) against f_lib
#   f_runs.py W    registered runs A-D, worker W = 0 | 1 (skips finished ones; about 9 core-minutes; up to ~2.5 GB per worker)
#   f_report.py    results/f1.txt, f1.json;   make_plots.py   plots/floor_valleys_vs_q.png, floor_by_rule.png, floor_bending_angle.png
# As run: a server restart interrupted f_validate2.py once; it was rerun after the registered runs (no code changed).
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -fcx-limited-range -shared -fPIC -o libsplice.so splice.c
python3 f_prereg.py > results/prereg_stdout.log
python3 f_validate.py > results/validate_stdout.log 2>&1
(python3 f_runs.py 0 >> results/worker0.log 2>&1 & python3 f_runs.py 1 >> results/worker1.log 2>&1 & wait)
python3 f_validate2.py > results/validate2_stdout.log 2>&1
python3 f_report.py > results/f1_stdout.log 2>&1
python3 make_plots.py
