#!/bin/bash
# Plan S: splice smoothness against beam loss on the 2D graded mesh (follow-up to sim_tenflow m2).  Nothing outside this folder is modified.
#   s_prereg.py     PRE-REGISTRATION: hypotheses H1-H7, geometry, job lists, registered numbers; running it only does algebra on the rule
#                   matrices (results/prereg_algebra.json).  results/prereg_written.txt holds the time; results/*_as_registered.py.txt the code then.
#   splice.c -> libsplice.so, s_lib.py   mesh, splice rules 'S-<lin|cos|gauss>-<L>' (local rest-state fix), stepper, sector run, core scan, readings
#   s_runs.py W     all registered wave runs, worker W = 0 | 1 (skips runs already in results/scan, results/sector)
#   s_posthoc.py W  POST-HOC sector runs with the valley-resolved reading (results/posthoc)
#   s_report.py     results/s1.txt, s1.json: registered comparisons first, POST-HOC and extrapolation after, marked
#   make_plots.py   plots/splice_vs_length.png, splice_vs_wavenumber.png, splice_massive.png
#   results/run_notes.txt   what happened during the run (worker 1 died once, most likely the 8 GB memory limit, and was restarted)
#   scratch/        design-stage algebra (proto*.py), code regression on the old rules (reg_check.py), reading diagnostics (diag1.py, diag2.py)
# The wave runs take about 45 core-minutes (27 minutes on 2 cores as run); they are reused if the result files are present.
# Memory: do not analyse two q = 0.0125 core scans at once on 8 GB (s_runs.py puts one on each worker first; start worker 1 a few minutes late).
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -fcx-limited-range -shared -fPIC -o libsplice.so splice.c
python3 s_prereg.py > results/prereg_stdout.log 2>&1
(python3 s_runs.py 0 >> results/worker0.log 2>&1 & (sleep 330; python3 s_runs.py 1 >> results/worker1.log 2>&1) & wait)
(python3 s_posthoc.py 0 >> results/posthoc0.log 2>&1 & python3 s_posthoc.py 1 >> results/posthoc1.log 2>&1 & wait)
python3 s_report.py > results/s1_stdout.log 2>&1
python3 make_plots.py > results/plots_stdout.log 2>&1
date -u +%FT%TZ > results/run_all_finished.txt
