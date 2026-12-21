#!/bin/bash
# C2 design study: runs every test and rebuilds the plots.  About 5 minutes on 2 cores.
set -e
cd "$(dirname "$0")"
gcc -O2 -shared -fPIC -o libcwalk.so cwalk.c
(cd ../sim_quantum && md5sum *.py) > results/md5_sim_quantum_before.txt
python3 t6_wave2d.py mass > results/t6_mass_stdout.log 2>&1 &
P1=$!
python3 t6_wave2d.py vac > results/t6_vac_stdout.log 2>&1 &
P2=$!
wait $P1 $P2
python3 t1_dispersion.py > results/t1_stdout.log
python3 t2_rays.py > results/t2_stdout.log
python3 t3_gravimeter.py --extra > results/t3_stdout.log
python3 t4_bell.py > results/t4_stdout.log
python3 t5_edges.py > results/t5_stdout.log
python3 t6_wave2d.py rays > results/t6_rays_stdout.log
python3 t6_wave2d.py combine > results/t6_stdout.log
(cd ../sim_quantum && md5sum *.py) | diff - results/md5_sim_quantum_before.txt && echo "sim_quantum unchanged" > results/md5_check.txt
python3 make_plots.py
cat results/t1.txt results/t2.txt results/t3.txt results/t4.txt results/t5.txt results/t6.txt > results/summary.txt
date -u +%FT%TZ > results/finished.txt
