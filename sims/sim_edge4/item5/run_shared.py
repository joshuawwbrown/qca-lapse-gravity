"""Shared finding: per-cell clocks on the board engine.  'merge' (round-2 frozen-cell rule) against 'queue'
(relabelling).  World of checks9/pileup.py; all distributions are exact enumerations."""
import json
import math
import os
from functools import partial

import _paths5
from engine import Engine, World, enumerate_runs, ScriptChooser, E, W, STAT
import setups
from setups import analyser, R, rec_sides, H_, V_, SQ2
from queue_engine import QueueEngine

TH = _paths5.load_thresholds()
RES = os.path.join(_paths5.ROOT, 'results')
OUT, DATA = [], {}
PATTERNS = {'no skipped tick': None, 'cell (9,6) skips one tick (t = 2)': [({(9, 6)}, 2, 3)], 'cell (9,6) skips six ticks (t = 1..6)': [({(9, 6)}, 1, 7)]}
ANGLES = {'0': 0.0, '22.5': math.pi/8, '45': math.pi/4}


def say(s=''):
    print(s)
    OUT.append(s)


def bell_world(frozen, b, bx=17):
    w = World(30, 14, 60)
    w.source(0, ['photon', 'photon'], {((12, 6, W, H_), (13, 6, E, H_)): SQ2, ((11, 6, W, H_), (13, 6, E, V_)): SQ2})
    analyser(w, (bx, 6), E, R(-b), 'B')
    if frozen:
        w.frozen = frozen
    return w, partial(rec_sides, sides=('B',))


def single_world(frozen, sign):
    w = World(30, 14, 60)
    w.source(0, ['photon'], {((12, 6, W, H_),): SQ2, ((11, 6, W, H_),): sign*SQ2})
    if frozen:
        w.frozen = frozen
    return w


def main():
    ok_all = True
    say('== S. per-cell clocks on the board engine: Bob\'s P(+) when a far cell on Alice\'s side skips ticks ==')
    say('   Alice\'s photon is in two successive time bins, entangled with Bob\'s polarisation.')
    table = {}
    for hop in ('merge', 'queue'):
        for pn, fr in PATTERNS.items():
            for an, b in ANGLES.items():
                w, rec = bell_world(fr, b)
                d, _ = enumerate_runs(lambda ch: QueueEngine(w, ch, hop=hop), rec)
                table[(hop, pn, an)] = d.get(('+',), 0.0)
    w, rec = bell_world(None, math.pi/4)
    d0, _ = enumerate_runs(lambda ch: Engine(w, ch), rec)
    for hop in ('merge', 'queue'):
        shifts = {}
        for pn in PATTERNS:
            say(f"   {hop:5s} | {pn:38s} | P(+) at 0, 22.5, 45 deg: " + ', '.join(f"{table[(hop, pn, an)]:.9f}" for an in ANGLES))
            for an in ANGLES:
                shifts[(pn, an)] = abs(table[(hop, pn, an)] - table[(hop, 'no skipped tick', an)])
        worst = max(shifts.values())
        if hop == 'merge':
            ok = all(abs(table[('merge', pn, '45')] - TH.S_MERGE_BOB_45) <= TH.EXACT_TOL and abs(table[('merge', pn, '0')] - TH.S_MERGE_BOB_0) <= TH.EXACT_TOL
                     for pn in PATTERNS if pn != 'no skipped tick') and worst >= TH.ABLATION_FAIL
            say(f"   merge: Bob's largest shift {worst:.6f} (pre-registered: 0.5 -> {TH.S_MERGE_BOB_45} at 45 deg): {'signals, as predicted' if ok else 'NOT as predicted'}")
        else:
            ok = worst <= TH.NOSIG_TOL
            say(f"   queue: Bob's largest shift {worst:.1e} (needed <= {TH.NOSIG_TOL:.0e}): {'PASS' if ok else 'FAIL'}")
        ok_all &= ok
        DATA[hop] = dict(table={f'{pn} | {an}': table[(hop, pn, an)] for pn in PATTERNS for an in ANGLES}, worst_shift=worst, ok=bool(ok))
    say(f"   plain engine, no frozen cells, 45 deg: P(+) = {d0.get(('+',), 0.0):.9f}")

    say('\n== S. one photon in two time bins (no partner): norm^2 before renormalising, and where the copies end ==')
    DATA['single'] = {}
    for hop in ('merge', 'queue'):
        for sign, nm, pre in ((1, 'in phase', TH.S_MERGE_NORM_INPHASE), (-1, 'antiphase', TH.S_MERGE_NORM_ANTIPHASE)):
            for pn, fr in PATTERNS.items():
                if fr is None:
                    continue
                e = QueueEngine(single_world(fr, sign), ScriptChooser([]), hop=hop, gc=False).run()
                n2 = [x[2] for x in e.norm_log]
                final = n2[-1]
                stuck = sum(1 for q in e.qs.values() for c in q.amps for l in c if l[2] <= STAT)
                if hop == 'merge':
                    ok = abs(final - pre) <= 1e-12
                    verdict = f"pre-registered {pre}: {'as predicted' if ok else 'NOT as predicted'}"
                else:
                    ok = max(abs(x - 1.0) for x in n2) <= TH.NORM_TOL and stuck == 0
                    verdict = f"needed 1 within {TH.NORM_TOL:.0e}, none stuck: {'PASS' if ok else 'FAIL'}"
                ok_all &= ok
                say(f"   {hop:5s} | {nm:9s} | {pn:38s} | norm^2 at the end {final:.12f}; live copies left at tick 59: {stuck}; {verdict}")
                DATA['single'][f'{hop} | {nm} | {pn}'] = dict(norm2=final, stuck=stuck, ok=bool(ok))
    e = QueueEngine(single_world(PATTERNS['cell (9,6) skips six ticks (t = 1..6)'], 1), ScriptChooser([]), hop='queue', gc=False)
    peak = 0
    orig = e._housekeeping

    def hk():
        nonlocal peak
        for q in e.qs.values():
            peak = max(peak, len({l for c in q.amps for l in c if l[2] <= STAT and (l[0], l[1]) == (9, 6)}))
        orig()
    e._housekeeping = hk
    e.run()
    say(f"   queue: distinct time bins held at once in the cell that skipped six ticks (two-bin photon): {peak}")
    DATA['queue_peak_bins'] = peak

    say('\n== S. found during this run (not pre-registered): the absorbing lattice edge of sim_quantum merges time bins ==')
    say('   Same pair, no cell skips a tick, Bob analyses AFTER both of Alice\'s time bins have left through the West edge.')
    row = {}
    for nm, mk in (('sim_quantum Engine', lambda w: (lambda ch: Engine(w, ch))), ('QueueEngine, edge record with tick', lambda w: (lambda ch: QueueEngine(w, ch, hop='queue')))):
        ps = []
        for an, b in ANGLES.items():
            w, rec = bell_world(None, b, bx=26)
            d, _ = enumerate_runs(mk(w), rec)
            ps.append(d.get(('+',), 0.0))
        row[nm] = ps
        say(f"   {nm:36s} | Bob P(+) at 0, 22.5, 45 deg: " + ', '.join(f'{p:.9f}' for p in ps))
    okq = max(abs(p - 0.5) for p in row['QueueEngine, edge record with tick']) <= TH.NOSIG_TOL
    ok_all &= okq
    say(f"   edge record with tick: Bob's largest shift from 1/2 {max(abs(p - 0.5) for p in row['QueueEngine, edge record with tick']):.1e} (needed <= {TH.NOSIG_TOL:.0e}): {'PASS' if okq else 'FAIL'}")
    DATA['edge'] = dict(row, ok=bool(okq))
    worst = 0.0
    specs = [('bell_world', (0.3, ('pol', 1.1), 3, 4)), ('bell_world', (0.0, ('mz', 0.7), 3, 3)), ('mz_world', (1.0,)), ('mz_world', (0.4, (0.5,))), ('hom_world', ()), ('ghz_world', ('xyy', (3, 3, 3)))]
    for b, args in specs:
        w, rec = getattr(setups, b)(*args)
        d0, _ = enumerate_runs(lambda ch: Engine(w, ch), rec)
        d1, _ = enumerate_runs(lambda ch: QueueEngine(w, ch, hop='queue'), rec)
        worst = max(worst, max(abs(d0.get(k, 0.0) - d1.get(k, 0.0)) for k in set(d0) | set(d1)))
    okr = worst <= TH.REGRESS_TOL
    ok_all &= okr
    say(f"   regression, one-tick packets, {len(specs)} round-0 worlds (Bell, Mach-Zehnder with and without a marker, HOM, GHZ): QueueEngine vs Engine, largest difference {worst:.1e} "
        f"(needed <= {TH.REGRESS_TOL:.0e}): {'PASS' if okr else 'FAIL'}")
    DATA['regression'] = dict(worst=worst, ok=bool(okr))
    DATA['pass'] = bool(ok_all)
    say(f"\nSHARED overall: {'PASS' if ok_all else 'FAIL'}")
    json.dump(DATA, open(os.path.join(RES, 'item5_shared.json'), 'w'), indent=1)
    open(os.path.join(RES, 'item5_shared.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
