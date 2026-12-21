#!/bin/sh
# Item E of plans/round_dec20_plan.md (V2): k-space census of four-component 3D walks.  About 1 minute, one core.  Needs numpy, matplotlib.
set -e
cd "$(dirname "$0")"
mkdir -p results plots
python3 e_thresholds.py
python3 e_census.py > results/e_census_stdout.log
python3 make_plots.py > results/plots_stdout.log
tail -n 1 results/e_census.txt
date -u +"run_all finished %Y-%m-%dT%H:%M:%SZ" > results/run_all_finished.txt
