#!/bin/sh
# Test A (clock precision): rebuilds the kernel and reproduces every number and plot from scratch.  About 1 minute on 2 cores.
set -e
cd "$(dirname "$0")"
mkdir -p results plots
gcc -O3 -march=native -shared -fPIC -o libawalk.so walk.c -lm
python3 a1_round.py  > results/a1_round_stdout.log
python3 a2_carry.py  > results/a2_carry_stdout.log
python3 a3_budget.py > results/a3_budget_stdout.log
python3 make_plots.py > results/plots_stdout.log
tail -n 1 results/a1_round.txt results/a2_carry.txt results/a3_budget.txt
date -u +"run_all finished %Y-%m-%dT%H:%M:%SZ" > results/run_all_finished.txt
