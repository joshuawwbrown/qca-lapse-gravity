#!/bin/sh
# Plan W, in the order it was run (results/run_notes.txt has what was changed after first outputs)
cd "$(dirname "$0")"
python3 w_prereg.py                       # stamp (kept if present)
python3 w_scan.py; python3 w_scan2.py     # band scans made before the pre-registration (choice of rho)
python3 w_runs.py 0 > results/worker0.log 2>&1 &
python3 w_runs.py 1 > results/worker1.log 2>&1 &
wait
python3 w_td.py > results/td_stdout.log 2>&1
python3 w_1d.py > results/reg1d_stdout.log 2>&1
python3 w_report.py > results/w1_stdout.log 2>&1
python3 make_plots.py
