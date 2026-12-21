#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f "g_runs.py|g_helper.py" > /dev/null; do sleep 2; done
date -u +%Y-%m-%dT%H:%M:%SZ > results/runs_finished.txt
(python3 g_posthoc.py 0 >> results/posthoc0.log 2>&1 & python3 g_posthoc.py 1 >> results/posthoc1.log 2>&1 & wait)
date -u +%Y-%m-%dT%H:%M:%SZ > results/posthoc_finished.txt
python3 g_validate.py > results/validate_stdout.log 2>&1
date -u +%Y-%m-%dT%H:%M:%SZ > results/validate_finished.txt
