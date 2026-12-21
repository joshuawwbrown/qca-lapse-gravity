"""Test 2 (blocking).  Exact enumerations on the stored two-time-bin Bell world, the two-photon splitter, and the
classical jam automaton.  Writes results/t2.txt, results/t2.json."""
import json
import math
import os
import time
from collections import defaultdict
from functools import partial

import blocking_engine as BE
from engine import Engine, World, BeamSplitter, ScriptChooser, enumerate_runs, E, N, W, S, STAT
from setups import analyser, R, rec_sides, rec_multi, H_, V_, SQ2
from queue_engine import QueueEngine
import jam_automaton as JA
import d14_thresholds as TH

RES = os.path.join(BE.HERE, 'results')
OUT, DATA = [], {}
ANGLES = {'0': 0.0, '22.5': math.pi/8, '45': math.pi/4}
VARIANTS = ('config', 'amp', 'queue', 'reflect', 'merge')
NAMES = {'config': 'blocking per configuration', 'amp': 'blocking keyed on the cell (any amplitude)', 'queue': 'queue (stored rule 15)',
         'reflect': 'reflect (extra)', 'merge': 'merge (stored round-2 rule)'}


def say(s=''):
    print(s, flush=True)
    OUT.append(s)


def make(variant, w, **kw):
    if variant in ('queue', 'merge'):
        return lambda ch: QueueEngine(w, ch, hop=variant, **kw)
    return lambda ch: BE.BlockingEngine(w, ch, hop=variant, **kw)


def bell_world(frozen, b, bx=17, T=60):
    w = World(30, 14, T)
    w.source(0, ['photon', 'photon'], {((12, 6, W, H_), (13, 6, E, H_)): SQ2, ((11, 6, W, H_), (13, 6, E, V_)): SQ2})
    if b is not None:
        analyser(w, (bx, 6), E, R(-b), 'B')
    if frozen:
        w.frozen = frozen
    return w


def single_world(frozen, sign):
    w = World(30, 14, 60)
    w.source(0, ['photon'], {((12, 6, W, H_),): SQ2, ((11, 6, W, H_),): sign*SQ2})
    w.frozen = frozen
    return w


def rec_first_b(eng):
    """Bob's own photon arrives first; a returning photon of Alice (reflect rule) is a later event and is not Bob's result"""
    ev = sorted((t, name) for (t, name, _o, _q) in eng.events if name.startswith('B:'))
    return (ev[0][1].split(':')[1],) if ev else ('none',)


def alice_x(mk):
    """exact distribution of the cell (x) of Alice's photon at the end of the run, summed over Bob's outcomes"""
    dist, script = defaultdict(float), []
    while True:
        ch = ScriptChooser(script)
        eng = mk(ch)
        eng.run()
        p = 1.0
        for _n, pr, _k in ch.trace:
            p *= pr
        pid = eng.source_pids[0][0]
        qs = [q for q in eng.qs.values() if pid in q.pids]
        assert len(qs) == 1 and not qs[0].pending
        q = qs[0]
        i, n2 = q.pids.index(pid), eng._norm2(q.amps)
        for cfg, a in q.amps.items():
            assert cfg[i][2] < STAT
            dist[cfg[i][0]] += p*abs(a)**2/n2
        full = [k for _n, _pr, k in ch.trace]
        j = len(full) - 1
        while j >= 0 and full[j] + 1 >= ch.trace[j][0]:
            j -= 1
        if j < 0:
            return dict(dist)
        script = full[:j] + [full[j] + 1]


def tv(d1, d2):
    return 0.5*sum(abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in set(d1) | set(d2))


def bob_side():
    say("== 2.1 Bob's P(+) when a far cell on Alice's side stops (two-time-bin pair; exact) ==")
    res = {}
    for v in VARIANTS:
        tab = {}
        for pn, fr in TH.T2_PATTERNS.items():
            for an, b in ANGLES.items():
                d, _ = enumerate_runs(make(v, bell_world(fr, b)), rec_first_b)
                tab[(pn, an)] = d.get(('+',), 0.0)
            say(f"   {NAMES[v]:44s} | {pn:36s} | P(+) at 0, 22.5, 45 deg: " + ', '.join(f"{tab[(pn, an)]:.9f}" for an in ANGLES))
        shift = max(abs(tab[(pn, an)] - tab[('no stop', an)]) for pn in TH.T2_PATTERNS for an in ANGLES)
        as_reg = all(abs(tab[(pn, '45')] - TH.T2_BOB45[v][pn]) <= TH.T2_EXACT for pn in TH.T2_PATTERNS)
        merged22 = all(abs(tab[(pn, '22.5')] - TH.T2_BOB_22) <= TH.T2_EXACT for pn in TH.T2_PATTERNS if TH.T2_BOB45[v][pn] == 1.0)
        say(f"   -> largest shift of Bob's result {shift:.3g}; 45 deg values as pre-registered: {'yes' if as_reg and merged22 else 'NO'}")
        res[v] = dict(table={f'{pn} | {an}': tab[(pn, an)] for pn in TH.T2_PATTERNS for an in ANGLES}, bob_shift=shift, as_registered=bool(as_reg and merged22))
    return res


def alice_side():
    say("\n== 2.2 Alice's side: where her photon is at the end, for Bob analysing at 0 deg (H/V) or 45 deg (stop t = 1..8) ==")
    res = {}
    fr = [({(9, 6)}, 1, 9)]
    for v in ('config', 'amp', 'queue', 'reflect'):
        T = 5 if v == 'reflect' else 14
        ds = [alice_x(make(v, bell_world(fr, b, bx=14, T=T), gc=False)) for b in (0.0, math.pi/4, math.pi/8)]
        shift = max(tv(ds[0], ds[1]), tv(ds[0], ds[2]), tv(ds[1], ds[2]))
        exp = TH.T2_ALICE_X[v]
        as_reg = tv(ds[0], exp[0]) <= TH.T2_EXACT and tv(ds[1], exp[1]) <= TH.T2_EXACT and abs(tv(ds[0], ds[1]) - TH.T2_ALICE_TV[v]) <= TH.T2_EXACT
        fmt = lambda d: '{' + ', '.join(f'x={k}: {d[k]:.6f}' for k in sorted(d)) + '}'
        say(f"   {NAMES[v]:44s} | Bob 0 deg: {fmt(ds[0])}; Bob 45 deg: {fmt(ds[1])} | shift {shift:.3g} (pre-registered {TH.T2_ALICE_TV[v]}): {'as registered' if as_reg else 'NOT as registered'}")
        res[v] = dict(bob0={str(k): x for k, x in ds[0].items()}, bob45={str(k): x for k, x in ds[1].items()}, alice_shift=shift, as_registered=bool(as_reg))
    return res


def norms():
    say("\n== 2.3 one photon in two time bins, stop t = 1..6: norm^2 of the table before renormalising ==")
    res = {}
    fr = TH.T2_PATTERNS['stop t=1..6']
    for v in ('config', 'amp', 'queue', 'reflect'):
        vals = []
        for sign in (1, -1):
            e = make(v, single_world(fr, sign), gc=False)(ScriptChooser([])).run()
            vals.append(e.norm_log[-1][2])
        ok = all(abs(a - b) <= TH.T2_NORM_TOL for a, b in zip(vals, TH.T2_NORM[v]))
        say(f"   {NAMES[v]:44s} | in phase {vals[0]:.12f}, antiphase {vals[1]:.12f} (pre-registered {TH.T2_NORM[v][0]}, {TH.T2_NORM[v][1]}): {'as registered' if ok else 'NOT as registered'}")
        res[v] = dict(in_phase=vals[0], antiphase=vals[1], isometry=bool(max(abs(x - 1) for x in vals) <= TH.T2_NORM_TOL), as_registered=bool(ok))
    return res


def hom_world(T):
    w = World(12, 12, 40)
    w.source(0, ['photon', 'photon'], {((1, 6, E, H_), (6, 1, N, H_)): 1.0})
    w.put((6, 6), BeamSplitter(T, '/'))
    w.detector((9, 6), 'P:DE')
    w.detector((6, 9), 'P:DN')
    return w


def rec_first(eng):
    ev = sorted((t, name) for (t, name, _o, _q) in eng.events)
    return (ev[0][1],)


def splitter():
    say("\n== 2.4 two identical photons on one splitter (occupation numbers): coincidence P(one in each detector) ==")
    res = {}
    ok_all = True
    for T in (0.5, 0.6, 0.8):
        w = hom_world(T)
        ref, _ = enumerate_runs(lambda ch: Engine(w, ch, bosonic=True), rec_multi)
        blk, _ = enumerate_runs(lambda ch: BE.BlockingEngine(w, ch, hop='config', bosonic=True), rec_multi)
        one = {}
        for nm, pr in (('E first', (E, N, W, S)), ('N first', (N, E, W, S))):
            one[nm], _ = enumerate_runs(lambda ch: BE.BlockingEngine(w, ch, hop='config', one_intake=True, priority=pr, bosonic=True), rec_multi)
        c = lambda d: d.get(('DE', 'DN'), 0.0)
        d_nolimit = max(abs(ref.get(k, 0) - blk.get(k, 0)) for k in set(ref) | set(blk))
        d_order = max(abs(one['E first'].get(k, 0) - one['N first'].get(k, 0)) for k in set(one['E first']) | set(one['N first']))
        ok = (abs(c(ref) - TH.T2_HOM_REF[T]) <= TH.T2_EXACT and abs(c(one['E first']) - TH.T2_HOM_ONE_INTAKE[T]) <= TH.T2_EXACT
              and d_nolimit <= TH.T2_HOM_NO_INTAKE_LIMIT_DIFF and d_order <= TH.T2_ORDER_INTEGRATED_DIFF)
        ok_all &= ok
        say(f"   T = {T}: stored rule {c(ref):.6f} (reference {TH.T2_HOM_REF[T]}); blocking, no intake limit: differs by {d_nolimit:.1e}; "
            f"one at a time: {c(one['E first']):.6f} (pre-registered {TH.T2_HOM_ONE_INTAKE[T]}); served-first order changes the counts by {d_order:.1e}: {'as registered' if ok else 'NOT as registered'}")
        res[str(T)] = dict(stored=c(ref), blocking_no_limit_diff=d_nolimit, one_at_a_time=c(one['E first']), order_diff_counts=d_order, as_registered=bool(ok))
    w = hom_world(0.8)
    fc = {}
    for nm, pr in (('E first', (E, N, W, S)), ('N first', (N, E, W, S))):
        d, _ = enumerate_runs(lambda ch: BE.BlockingEngine(w, ch, hop='config', one_intake=True, priority=pr, bosonic=True), rec_first)
        fc[nm] = d.get(('P:DE',), 0.0)
    ok = all(abs(fc[k] - TH.T2_ORDER_FIRST_CLICK[k]) <= TH.T2_EXACT for k in fc)
    ok_all &= ok
    say(f"   T = 0.8, one at a time: P(first click is at DE) = {fc['E first']:.6f} if the East-mover is served first, {fc['N first']:.6f} if the North-mover is "
        f"(pre-registered 0.8, 0.2): {'as registered' if ok else 'NOT as registered'} -> the order shows in arrival times, not in total counts")
    res['first_click'] = dict(fc, as_registered=bool(ok))
    res['as_registered'] = bool(ok_all)
    return res


def jams():
    say("\n== 2.5 deadlocks and jams, definite packets, 60 ticks (strict = literal reading; lenient = refused only behind a stopped cell) ==")
    res = {}
    line = lambda c: c[0]
    # free head-on pair
    for rule, key in (('strict', 'free_headon_strict'), ('lenient', 'free_headon_lenient')):
        p, _ = JA.run({'A': ((3,), (1,)), 'B': ((4,), (-1,))}, [], 60, rule, order=line)
        stuck = p['A'][0] == (3,) and p['B'][0] == (4,)
        res[key] = stuck
        say(f"   head-on pair in open space, {rule:7s}{' (one packet per cell)' if rule == 'strict' else ''}: {'stuck for good' if stuck else 'pass each other'} (pre-registered {'stuck' if TH.T2_DEADLOCK[key] else 'pass'})")
    # head-on across a released stop, no capacity cap
    for nm, order, key in (('West cell first', line, 'released_headon_strict_west_first'), ('East cell first', lambda c: -c[0], 'released_headon_strict_east_first')):
        p, _ = JA.run({'A': ((4,), (1,)), 'P': ((5,), (-1,))}, [((5,), 0, 5)], 60, 'strict', order=order, capacity_one=False)
        stuck = p['A'][0] == (4,) and p['P'][0] == (5,)
        res[key] = stuck
        say(f"   packet inside a stopped cell facing a waiting sender, strict without a cap, {nm}: {'stuck for good' if stuck else 'clears'} (pre-registered {'stuck' if TH.T2_DEADLOCK[key] else 'clears'})")
    # shell
    shell = {'w': ((-2, 0), (1, 0)), 'e': ((2, 0), (-1, 0)), 's': ((0, -2), (0, 1)), 'n': ((0, 2), (0, -1))}
    for rule, key in (('strict', 'shell_strict'), ('lenient', 'shell_lenient')):
        p, _ = JA.run(shell, [((0, 0), 0, 6)], 60, rule, order=lambda c: (c[0], c[1]))
        out = sum(1 for n, (c, d) in p.items() if sum(a*b for a, b in zip(c, d)) >= 3)
        res[key] = out == 0
        say(f"   four packets converging on a cell stopped for 6 ticks, {rule:7s}: {out} of 4 are through after 60 ticks (pre-registered {'0' if TH.T2_DEADLOCK[key] else '4'})")
    # jam
    for rule in ('strict', 'lenient'):
        inj = {3*k: (f'p{k}', (0,), (1,)) for k in range(6)}
        _p, hist = JA.run({}, [((20,), 0, 40)], 60, rule, order=lambda c: -c[0], inject=inj)
        cells = sorted(c[0] for c in hist[39].values())
        dens = len(cells)/(max(cells) - min(cells) + 1)
        gaps = sorted(next(t for t, h in enumerate(hist) if n in h and h[n][0] >= 25) for n in hist[-1])
        res[f'jam_{rule}'] = dict(cells_at_release=cells, density=dens, exit_ticks=gaps)
        say(f"   six packets sent 3 ticks apart into a 40-tick stop, {rule:7s}: at release they fill cells {cells[0]}..{cells[-1]} ({dens:.2f} per cell, pre-registered {TH.T2_JAM_DENSITY}); "
            f"they pass cell 25 at ticks {gaps} (the 3-tick spacing is gone)")
    ok = all(res[k] == v for k, v in TH.T2_DEADLOCK.items()) and all(abs(res[f'jam_{r}']['density'] - TH.T2_JAM_DENSITY) < 1e-12 for r in ('strict', 'lenient'))
    say(f"   all as pre-registered: {'yes' if ok else 'NO'}")
    res['as_registered'] = bool(ok)
    return res


def main():
    t0 = time.time()
    DATA['bob'] = bob_side()
    DATA['alice'] = alice_side()
    DATA['norm'] = norms()
    DATA['splitter'] = splitter()
    DATA['jam'] = jams()
    say("\n== 2.6 verdict per rule (no-signalling needs both sides <= 1e-9; isometry needs norm 1) ==")
    verdict = {}
    for v in ('config', 'amp', 'queue', 'reflect'):
        bs, al, iso = DATA['bob'][v]['bob_shift'], DATA['alice'][v]['alice_shift'], DATA['norm'][v]['isometry']
        ok = bs <= TH.T2_NOSIG and al <= TH.T2_NOSIG and iso
        clear_fail = (bs >= TH.T2_ABLATION_FAIL) or (al >= TH.T2_ABLATION_FAIL)
        verdict[v] = dict(passes=bool(ok), bob_shift=bs, alice_shift=al, isometry=iso, as_registered=bool(ok == TH.T2_PASSES[v] and (ok or clear_fail)))
        say(f"   {NAMES[v]:44s}: Bob shift {bs:.3g}, Alice shift {al:.3g}, isometry {'yes' if iso else 'NO'} -> {'PASS' if ok else 'FAIL'} "
            f"(pre-registered {'pass' if TH.T2_PASSES[v] else 'fail'}): {'as registered' if verdict[v]['as_registered'] else 'NOT as registered'}")
    DATA['verdict'] = verdict
    DATA['runtime_s'] = time.time() - t0
    say(f"\n(runtime {DATA['runtime_s']:.1f} s)")
    json.dump(DATA, open(os.path.join(RES, 't2.json'), 'w'), indent=1)
    open(os.path.join(RES, 't2.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
