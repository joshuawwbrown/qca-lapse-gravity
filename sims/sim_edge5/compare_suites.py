"""Compare the suite reruns made after the sim_quantum edge fix with the results stored by the earlier rounds.
Writes results/suite_compare.json / .txt.  Rows are compared on (test, result, engine value, reference value, note)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RES = os.path.join(HERE, 'results')
OUT, J = [], {}


def say(s=''):
    print(s)
    OUT.append(s)


def rows_cmp(name, old, new, keys):
    if not os.path.exists(new):
        say(f"{name}: NOT RERUN (no file {os.path.relpath(new, HERE)})")
        J[name] = dict(rerun=False)
        return
    a, b = json.load(open(old)), json.load(open(new))
    ra, rb = a['rows'], b['rows']
    okw = ('PASS', 'FAILS (as predicted)', 'FAIL (expected)')
    verdict = [(x['test'], x['result'], y['result']) for x, y in zip(ra, rb) if (x['test'], x['result']) != (y['test'], y['result'])]
    value = [(x['test'], {k: (x.get(k), y.get(k)) for k in keys if x.get(k) != y.get(k)}) for x, y in zip(ra, rb) if any(x.get(k) != y.get(k) for k in keys)]
    n_ok = lambda rows: sum(1 for x in rows if any(x['result'].startswith(w) for w in okw) or 'does NOT fail' in x['result'])  # noqa: E731
    J[name] = dict(rerun=True, rows_old=len(ra), rows_new=len(rb), verdicts_differing=verdict, values_differing=value, runtime_old=a.get('runtime_s'), runtime_new=b.get('runtime_s'))
    say(f"{name}: rows {len(ra)} -> {len(rb)}; verdicts differing: {len(verdict)}; rows with any differing printed value: {len(value)}; runtime {a.get('runtime_s', 0):.0f} s -> {b.get('runtime_s', 0):.0f} s")
    for t in verdict:
        say(f"      verdict changed: {t}")
    for t, d in value:
        say(f"      value changed: {t}: {d}")


rows_cmp('sim_quantum run_tests.py', os.path.join(BASE, 'sim_quantum/results/tests.json'), os.path.join(RES, 'sim_quantum_after/results/tests.json'), ('engine', 'reference', 'note'))
# run_burn_tests.py changes into its own folder, so the rerun OVERWROTE sim_burns/results/burn_tests.json (the stored
# json of the earlier round is gone; a copy of the new one is in sim_burns_after/results).  The stored stdout log of
# the earlier round is intact and prints every row with its value: compare the two logs row by row.
import re  # noqa: E402
strip = lambda p: [re.sub(r'^\[\s*[\d.]+s\]\s*', '', l) for l in open(p).read().splitlines() if l.startswith('[')]  # noqa: E731
la, lb = strip(os.path.join(BASE, 'sim_burns/results/run_burn_tests.log')), strip(os.path.join(RES, 'sim_burns_after/run_burn_tests.log'))
same = sum(x == y for x, y in zip(la, lb))
J['sim_burns run_burn_tests.py'] = dict(rerun=True, rows_old=len(la), rows_new=len(lb), identical_log_rows=same, differing=[(x, y) for x, y in zip(la, lb) if x != y],
                                        note='stored burn_tests.json overwritten by the rerun; comparison is of the printed rows (stored log vs new log)')
say(f"sim_burns run_burn_tests.py: printed rows {len(la)} -> {len(lb)}; identical (test, verdict, value, threshold, note): {same}   [stored burn_tests.json was overwritten by this rerun; log-to-log comparison]")
rows_cmp('sim_burns B3b (sim_quantum suite on BurnEngine)', os.path.join(BASE, 'sim_burns/results/regress_burn_engine/results/tests.json'),
         os.path.join(RES, 'burn_regress_after/results/tests.json'), ('engine', 'reference', 'note'))
for nm, f in (('sim_quantum run_tests.py', 'sim_quantum_after/run_tests.log'), ('sim_burns run_burn_tests.py', 'sim_burns_after/run_burn_tests.log'), ('sim_burns B3b', 'burn_regress_after/run_tests.log')):
    p = os.path.join(RES, f)
    if os.path.exists(p + '.done'):
        say(f"{nm}: last line of the rerun log: {[l for l in open(p).read().splitlines() if l.strip()][-1]}")
# cost metrics (run_cost.py): compare everything except wall times
pc_old, pc_new = os.path.join(BASE, 'sim_quantum/results/cost.json'), os.path.join(RES, 'sim_quantum_after/results/cost.json')
if os.path.exists(pc_new) and os.path.exists(os.path.join(RES, 'sim_quantum_after/run_cost.log.done')):
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k not in ('t', 'dt', 'runtime_s', 'time', 'seconds', 'wall')}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o
    a, b = strip(json.load(open(pc_old))), strip(json.load(open(pc_new)))
    diffs = []

    def walk(x, y, path):
        if type(x) != type(y):
            diffs.append((path, x, y))
        elif isinstance(x, dict):
            for k in sorted(set(x) | set(y)):
                walk(x.get(k), y.get(k), path + '/' + str(k))
        elif isinstance(x, list):
            if len(x) != len(y):
                diffs.append((path, len(x), len(y)))
            else:
                for i, (u, v) in enumerate(zip(x, y)):
                    walk(u, v, path + f'[{i}]')
        elif x != y:
            diffs.append((path, x, y))
    walk(a, b, '')
    timing = [d for d in diffs if d[0].rsplit('/', 1)[-1] in ('runtime', 'runtime_s', 't', 'dt')]
    other = [d for d in diffs if d not in timing]
    J['sim_quantum run_cost.py'] = dict(rerun=True, differing_other_than_wall_time=other[:40], n_wall_time_entries_differing=len(timing))
    say(f"sim_quantum run_cost.py: entries differing other than wall times: {len(other)}; wall-time entries differing: {len(timing)}")
    for d in other[:12]:
        say(f"      {d}")
else:
    say('sim_quantum run_cost.py: NOT RERUN (or not finished)')
    J['sim_quantum run_cost.py'] = dict(rerun=False)
json.dump(J, open(os.path.join(RES, 'suite_compare.json'), 'w'), indent=1, default=str)
open(os.path.join(RES, 'suite_compare.txt'), 'w').write('\n'.join(OUT) + '\n')
