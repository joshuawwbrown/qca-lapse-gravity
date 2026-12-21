"""B3b: run the whole sim_quantum test suite (run_tests.py, unmodified) with BurnEngine
substituted for Engine, then compare every row with the plain rerun.
Usage: python3 regress_with_burn_engine.py   (about 11 min on 2 cores)
Writes results/regress_burn_engine/{run_tests.log is the caller's stdout, results/tests.json}
and results/regress_compare.json."""
import json
import multiprocessing as mp
import os
import sys

import _paths

HERE = _paths.HERE


def _which(_):
    import harness
    return harness.Engine.__name__


def compare():
    a = json.load(open(os.path.join(HERE, 'results/regress_plain/results/tests.json')))['rows']
    b = json.load(open(os.path.join(HERE, 'results/regress_burn_engine/results/tests.json')))['rows']
    ok = ('PASS', 'FAILS (as predicted)', 'FAIL (expected)')
    same_verdict = sum(1 for x, y in zip(a, b) if (x['test'], x['result']) == (y['test'], y['result']))
    same_value = sum(1 for x, y in zip(a, b) if (x['engine'], x['reference']) == (y['engine'], y['reference']))
    out = dict(rows_plain=len(a), rows_burn_engine=len(b), identical_verdicts=same_verdict,
               identical_engine_values=same_value,
               as_required_plain=sum(1 for x in a if x['result'] in ok),
               as_required_burn_engine=sum(1 for x in b if x['result'] in ok),
               differing=[(x['test'], x['result'], y['result']) for x, y in zip(a, b)
                          if (x['test'], x['result']) != (y['test'], y['result'])])
    json.dump(out, open(os.path.join(HERE, 'results/regress_compare.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'compare':
        compare()
        sys.exit(0)
    mp.set_start_method('fork')
    import harness
    from burn_engine import BurnEngine
    harness.Engine = BurnEngine          # every exact() and sampled run now builds a BurnEngine
    import run_tests
    out = os.path.join(HERE, 'results/regress_burn_engine')
    os.makedirs(os.path.join(out, 'results'), exist_ok=True)
    os.chdir(out)
    with harness.pool() as P:
        names = set(P.map(_which, range(8)))
    assert names == {'BurnEngine'}, names
    print('workers build:', names, flush=True)
    run_tests.main()
    compare()
