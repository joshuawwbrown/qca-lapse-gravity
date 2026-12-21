#!/bin/sh
# Plan WY, in the order it was run (results/run_notes.txt)
cd "$(dirname "$0")"
python3 y_scan.py                          # band scan made before the pre-registration
python3 y_prereg.py                        # stamp (kept if present)
python3 y_checks.py > results/checks_stdout.log 2>&1
python3 y_runs.py main_S-cos-12_xy S-cos-12 0.3 0.3 1 main
./run_packets.sh
python3 y_report.py > results/wy1_stdout.log 2>&1
python3 make_plots.py
python3 y_bound.py; python3 y_bound2.py 0.3 0.3; python3 y_bound2.py 0.0 0.0   # post hoc, slow (dense eigenproblems); then y_report.py again
python3 y_report.py > results/wy1_stdout.log 2>&1
