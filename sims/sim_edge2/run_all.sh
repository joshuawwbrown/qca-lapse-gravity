#!/bin/sh
# Plan F, Version 2 order: A, D, C, B, E, then plots.  Every driver writes results/<item>.json and .txt.
set -e
cd "$(dirname "$0")"
(cd itemA && python3 chain.py   > ../results/itemA_chain_stdout.log 2>&1)
(cd itemA && python3 kuhn3d.py  > ../results/itemA_3d_stdout.log 2>&1)
(cd itemD && python3 run_d.py   > ../results/itemD_stdout.log 2>&1)
(cd itemC && python3 strong.py  > ../results/itemC_stdout.log 2>&1)
(cd itemB && python3 bloch.py   > ../results/itemB_stdout.log 2>&1)
(cd itemE && python3 run_e.py   > ../results/itemE_stdout.log 2>&1)
python3 make_plots.py > results/plots_stdout.log 2>&1
(cd .. && md5sum -c sim_edge2/results/md5_before.txt > sim_edge2/results/md5_after_check.txt 2>&1) || echo "UPSTREAM FILES CHANGED" >> results/md5_after_check.txt
