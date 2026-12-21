#!/bin/bash
# Plan M: graded mesh ("stretched space as extra cells").  plans/tenflow_plan.md, "Version 2 after Fable critique".
# Nothing outside this folder is modified (results/md5_after_check.txt verifies the earlier folders).
#   m_thresholds.py   expectations and limits, written before the first run (results/thresholds_written.txt)
#   m_common.py       Report helper;  plotstyle.py  plot style (copied)
#   mesh.c -> libmesh.so, m_mesh.py   2D mesh, start rules (reflect, Y, T<L>; POST-HOC: W<M>, W<M>r), stepper, the two loss readings
#   m1_regress.py     1D regression: fall ratio R, Shapiro, massive lag, redshift, rays (bending, perihelion)     -> results/m1.txt
#   m2_mesh2d.py W    registered 2D runs, worker W = 0 | 1 (skips runs already in results/m2_runs)
#   m2_mesh2d.py W posthoc / m2_posthoc.py scan W   POST-HOC runs (wide splice, longer taper; single-start scan)
#   m2_report.py      assembles results/m2.txt (registered part first, POST-HOC part marked)
#   m3_totals.py      how mesh and packets read the ten totals (algebra + stored ten-flow numbers, cited)        -> results/m3.txt
#   m4_signal.py      mesh sourced by a superposed mass (signalling); cell insertion under a packet                -> results/m4.txt
#   make_plots.py     plots/tenflow_kappa.png, tenflow_heading.png, tenflow_signal_insertion.png
#   results/*firstrun*   logs of runs that were followed by a correction of the MEASUREMENT (kept, not regenerated)
#   results/mesh_registered_runs.c.txt, m_mesh_registered_runs.py.txt   the code as it was for the registered 2D runs
#   critique_scratch/    the critique's scratch (untouched)
# The 2D runs take ~25 core-minutes; they are reused if results/m2_runs and results/m2_scan are present (delete them to rerun).
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -fcx-limited-range -shared -fPIC -o libmesh.so mesh.c
python3 m1_regress.py > results/m1_stdout.log 2>&1
python3 m3_totals.py > results/m3_stdout.log 2>&1
python3 m4_signal.py > results/m4_stdout.log 2>&1
(python3 m2_mesh2d.py 0 >> results/m2_worker0.log 2>&1 & python3 m2_mesh2d.py 1 >> results/m2_worker1.log 2>&1 & wait)
(python3 m2_mesh2d.py 0 posthoc >> results/m2_posthoc_worker0.log 2>&1 & python3 m2_mesh2d.py 1 posthoc >> results/m2_posthoc_worker1.log 2>&1 & wait)
(python3 m2_posthoc.py scan 0 >> results/m2_scan_worker0.log 2>&1 & python3 m2_posthoc.py scan 1 >> results/m2_scan_worker1.log 2>&1 & wait)
python3 m2_report.py > results/m2_stdout.log 2>&1
python3 make_plots.py > results/plots_stdout.log 2>&1
(cd .. && md5sum -c sim_tenflow/results/md5_before.txt > sim_tenflow/results/md5_after_check.txt 2>&1) || true
date -u +%FT%TZ > results/run_all_finished.txt
