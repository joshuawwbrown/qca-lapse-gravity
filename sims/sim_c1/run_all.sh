#!/bin/sh
# Rebuilds every number and plot of the C1 test (about 12 minutes on 2 cores).
set -e
cd "$(dirname "$0")"
python3 test_c1_box.py
python3 -W ignore run_sources.py > results/sources_stdout.log 2>&1
python3 c1_analyse.py > /dev/null
python3 c1_nosig.py > /dev/null
python3 c1_lag_check.py > /dev/null
python3 c1_extrapolate.py > /dev/null
python3 c1_plots.py
