#!/bin/sh
# Reruns after the sim_quantum edge fix; outputs under sim_edge5/results/*_after so earlier results stay untouched.
# Stage-resumable (a stage with done.txt is skipped): the VM was restarted once in the middle of the first attempt.
cd "$(dirname "$0")/results"
stage() {  # dir, log, command...
    d=$1; log=$2; shift 2
    [ -f "$d/$log.done" ] && return 0
    (cd "$d" && date -u +%T > "$log.start" && "$@" > "$log" 2>&1 && date -u +%T > "$log.done")
}
stage sim_quantum_after run_tests.log python3 ../sim_quantum/run_tests.py
stage sim_burns_after run_burn_tests.log python3 ../sim_burns/run_burn_tests.py
stage sim_quantum_after run_cost.log python3 ../sim_quantum/run_cost.py
stage burn_regress_after run_tests.log python3 ../sim_edge5/rerun_burn_regress.py
