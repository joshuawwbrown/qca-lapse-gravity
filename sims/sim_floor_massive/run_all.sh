#!/bin/bash
# Plan G: seam-scattering floor for MASSIVE packets (coin angle th).  Nothing outside this folder is modified
# (sim_floor/f_rules.py, f_lib.ring, f_tdlib.py, libsplice.so and results/f1.json are read only).
#   g_prereg.py     PRE-REGISTRATION (expectation, design, hypotheses P1-P7, registered arithmetic)
#   g_lib.py        frequency-domain seam scattering with the coin (two half-space factors per substep; GMRES + FFT)
#   g_runs.py W     registered runs V1, V2, T1, T2, C, D (worker W = 0 | 1);  g_helper.py: the same jobs, largest first
#   g_posthoc.py W  POST-HOC grid in (th, u) (not registered)
#   g_validate.py   th = 0 regression, dense solve, time-domain packet (th = 0.2) incl. trapping check, rest state
#   g_report.py     results/g1.txt, g1.json;   make_plots.py   plots/massive_*.png
# As run (results/run_notes.txt): worker 0 stalled on one job (GMRES floor 2e-12 > rtol 1e-12); it was stopped and the last 9
# registered runs and the post-hoc grid used rtol 3e-12, at most 150 iterations.  Validation ran after the scans.
set -e
cd "$(dirname "$0")"
python3 g_prereg.py
(python3 g_runs.py 0 >> results/worker0.log 2>&1 & python3 g_runs.py 1 >> results/worker1.log 2>&1 & wait)
(python3 g_posthoc.py 0 >> results/posthoc0.log 2>&1 & python3 g_posthoc.py 1 >> results/posthoc1.log 2>&1 & wait)
python3 g_validate.py > results/validate_stdout.log 2>&1
python3 g_report.py > results/g1_stdout.log 2>&1
python3 make_plots.py
