#!/bin/sh
# Audit of sim_edge2 item D.  Order matters: check_independent.py and repairs.py read results/audit.json / check.json.
set -e
cd "$(dirname "$0")"
python3 audit.py             > results/audit_stdout.log 2>&1
python3 check_independent.py > results/check_stdout.log 2>&1
python3 repairs.py           > results/repairs_stdout.log 2>&1
python3 make_plots.py        > results/plots_stdout.log 2>&1
(cd .. && md5sum -c sim_edge3/results/md5_before.txt > sim_edge3/results/md5_after_check.txt 2>&1) || echo "UPSTREAM FILES CHANGED" >> results/md5_after_check.txt
