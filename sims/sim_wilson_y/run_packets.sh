#!/bin/sh
# packet runs, two at a time (the first, main_S-cos-12_xy, was run alone as a timing test with the same command line)
cd "$(dirname "$0")"
(
python3 y_runs.py w6b_S-cos-12_x S-cos-12 0.3 0.0 1 w6b
python3 y_runs.py main_S-cos-12_0 S-cos-12 0.0 0.0 1 main
python3 y_runs.py main_S-cos-12_x S-cos-12 0.3 0.0 1 main
python3 y_runs.py main_noseam_xy S-cos-12 0.3 0.3 0 main
python3 y_runs.py w6b_S-cos-12_xy S-cos-12 0.3 0.3 1 w6b
) > results/worker0.log 2>&1 &
(
python3 y_runs.py main_S-cos-16_0 S-cos-16 0.0 0.0 1 main
python3 y_runs.py main_S-cos-16_x S-cos-16 0.3 0.0 1 main
python3 y_runs.py main_S-cos-16_xy S-cos-16 0.3 0.3 1 main
python3 y_runs.py main_noseam_x S-cos-12 0.3 0.0 0 main
python3 y_runs.py main_noseam_0 S-cos-12 0.0 0.0 0 main
python3 y_runs.py w6b_S-cos-16_xy S-cos-16 0.3 0.3 1 w6b
) > results/worker1.log 2>&1 &
wait
