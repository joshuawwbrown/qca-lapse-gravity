"""sim_burns B3b again after the sim_quantum edge fix: the whole sim_quantum suite with BurnEngine substituted for
Engine (same substitution as sim_burns/regress_with_burn_engine.py), written under the current directory so that
sim_burns/results is not overwritten."""
import multiprocessing as mp
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, 'sim_burns'))
import _paths  # noqa: E402,F401


def _which(_):
    import harness
    return harness.Engine.__name__


if __name__ == '__main__':
    mp.set_start_method('fork')
    import harness
    from burn_engine import BurnEngine
    harness.Engine = BurnEngine
    import run_tests
    os.makedirs('results', exist_ok=True)
    with harness.pool() as P:
        names = set(P.map(_which, range(8)))
    assert names == {'BurnEngine'}, names
    print('workers build:', names, flush=True)
    run_tests.main()
