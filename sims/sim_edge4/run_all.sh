#!/bin/sh
# Plan G, Version 2 order: 9, 5 (shared, 5a, 5b), 8, then plots.  Every driver writes results/<item>.json and .txt.
set -e
cd "$(dirname "$0")"
(cd item5 && gcc -O3 -march=native -Wall -Wno-misleading-indentation -o grow_regions grow_regions.c -lm)
(cd item8 && gcc -O3 -march=native -Wall -shared -fPIC -o libwalk.so walk.c -lm)
(cd item9 && python3 run9.py      > ../results/item9_stdout.log 2>&1)
(cd item5 && python3 run_shared.py > ../results/item5_shared_stdout.log 2>&1)
(cd item5 && python3 run5a.py     > ../results/item5a_stdout.log 2>&1)
(cd item5 && python3 run5b.py     > ../results/item5b_stdout.log 2>&1)
(cd item8 && python3 run8.py      > ../results/item8_stdout.log 2>&1)
python3 make_plots.py > results/plots_stdout.log 2>&1
(cd .. && md5sum -c sim_edge4/results/md5_before.txt > sim_edge4/results/md5_after_check.txt 2>&1) || echo "UPSTREAM FILES CHANGED" >> results/md5_after_check.txt
