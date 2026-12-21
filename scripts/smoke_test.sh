#!/usr/bin/env bash
# Rerun the December 2026 rounds and compare their result files with the stored copies.
# Runtime lines (which change from run to run) are ignored. Takes ~20 minutes on 2 cores.
set -u
here="$(cd "$(dirname "$0")/.." && pwd)"
fail=0
for d in sim_dec20_A sim_dec20_B sim_dec20_C sim_dec20_E sim_dec21; do
  dir="$here/sims/$d"
  [ -f "$dir/run_all.sh" ] || { echo "skip $d (no run_all.sh)"; continue; }
  tmp="$(mktemp -d)"; cp -r "$dir/results" "$tmp/stored"
  echo "== $d"; ( cd "$dir" && bash run_all.sh > "$tmp/run.log" 2>&1 ) || { echo "   run_all.sh failed: see $tmp/run.log"; fail=1; continue; }
  for f in "$tmp"/stored/*.txt; do
    b="$(basename "$f")"; [ -f "$dir/results/$b" ] || continue
    if ! diff <(grep -v -i 'runtime\|run_all_\|started\|finished' "$f" | sed -E 's/\([0-9.]+ s\)//g') <(grep -v -i 'runtime\|run_all_\|started\|finished' "$dir/results/$b" | sed -E 's/\([0-9.]+ s\)//g') > /dev/null; then
      echo "   DIFFERS: $b"; fail=1
    fi
  done
done
[ $fail = 0 ] && echo "All rerun results match the stored ones." || echo "Some results differ (see above)."
exit $fail
