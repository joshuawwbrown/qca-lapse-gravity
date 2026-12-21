#!/bin/sh
# Test B (gravity of a mass in superposition): rebuilds the kernels and reproduces every number, the table and the plots.  About 1.5 minutes on 2 cores.
set -e
cd "$(dirname "$0")"
mkdir -p results plots
gcc -O3 -march=native -fopenmp -shared -fPIC -o libbkernel.so kernel.c -lm
python3 b1_theater.py > results/b1_theater_stdout.log
python3 b2_split.py   > results/b2_split_stdout.log
python3 b3_cost.py    > results/b3_cost_stdout.log
python3 b4_window.py  > results/b4_window_stdout.log
python3 b5_table.py   > results/b5_table_stdout.log
python3 make_plots.py > results/plots_stdout.log
tail -n 1 results/b1_theater.txt results/b2_split.txt results/b3_cost.txt results/b4_window.txt
date -u +"run_all finished %Y-%m-%dT%H:%M:%SZ" > results/run_all_finished.txt
