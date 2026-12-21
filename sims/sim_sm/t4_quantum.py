"""Test 4 (run first): quantum checks of the cell state machine written in the amplitude basis.
Three timer variants + the stay-amplitude rescue, three demand variants + one ablation; interference, CHSH, two-photon
bunching, mirror.  All numbers are exact enumerations (sm_engine.py) except the two-arm wave-packet run (sm_walk.py).
Writes results/t4.txt, results/t4.json."""
import math

import numpy as np

import sm_engine as E
import sm_thresholds as TH
import sm_walk as WK
from sm_common import Report

R = Report('t4')
say = R.say
S_CELL, FAR = 9, 30
ANGLES = {'0': 0.0, '22.5': math.pi/8, '45': math.pi/4}
NAMES = {'label': 'label timers (per copy; stored queue)', 'occ': 'occupancy-keyed cell state A/B', 'whole': 'whole-tick timer register per cell',
         'stay': 'stay amplitude (rule A coin; rescue)'}
COIN_CELLS = {x: 0.3 for x in range(5, 10)}


def bell_bins():
    """(|early>|H> + |late>|V>)/sqrt 2: packet 0 carries the time bins and moves West, packet 1 is parked far away"""
    return {((11, -1, E.H_, 0), (FAR, 0, E.H_, 0)): E.SQ2, ((12, -1, E.H_, 0), (FAR, 0, E.V_, 0)): E.SQ2}


def timer_world(variant, present=True, measure=None):
    if variant == 'stay':
        return E.World(coin=COIN_CELLS if present else None, measure=measure)
    return E.World(timer=variant, sleep={S_CELL: TH.T4_SLEEP_N} if present else None, measure=measure)


def part_timers():
    say("== 4.1 timer variants on the two-time-bin pair (sleep cell 9, timer 3; rescue: coin 0.3 in cells 5..9) ==")
    out = {}
    for v in ('label', 'occ', 'whole', 'stay'):
        # statistic B: pol side P(+), sleep cell absent / present, analyser read at tick 12
        pb = {}
        for present in (False, True):
            for an, ang in ANGLES.items():
                br = E.run(timer_world(v, present, {12: [(1, ang, 0.0)]}), bell_bins(), 12)
                pb[(present, an)] = E.p_record(br, 1, '+')
        shift_b = max(abs(pb[(True, an)] - pb[(False, an)]) for an in ANGLES)
        # statistic A: bin side final cell, pol side analyser at 0 deg or 45 deg at tick 0
        da = {an: E.marginal(E.run(timer_world(v, True, {0: [(1, ANGLES[an], 0.0)]}), bell_bins(), 12), 0) for an in ('0', '45')}
        shift_a = E.tv(da['0'], da['45'])
        # isometry: one packet in two bins, in phase and antiphase
        nrm = []
        for sign in (1, -1):
            br = E.run(timer_world(v, True), {((11, -1, E.H_, 0),): E.SQ2, ((12, -1, E.H_, 0),): sign*E.SQ2}, 12)
            nrm.append(sum(b.p*E.norm2(b.tab) for b in br))
        iso = max(abs(n - 1) for n in nrm) <= 1e-12
        passes = shift_b <= TH.T4_NOSIG and shift_a <= TH.T4_NOSIG and iso
        okb = abs(shift_b - TH.T4_POLSIDE_SHIFT[v]) <= TH.T4_EXACT
        oka = v not in TH.T4_BINSIDE_SHIFT or abs(shift_a - TH.T4_BINSIDE_SHIFT[v]) <= TH.T4_EXACT
        okn = max(abs(n - e) for n, e in zip(nrm, TH.T4_NORM[v])) <= 1e-12
        okp = passes == TH.T4_PASSES[v]
        say(f"   {NAMES[v]:40s} | pol side P(+) with the cell present, 0 / 22.5 / 45 deg: {pb[(True, '0')]:.9f}, {pb[(True, '22.5')]:.9f}, {pb[(True, '45')]:.9f} (absent: 0.5 at all three: "
            f"{max(abs(pb[(False, a)] - 0.5) for a in ANGLES):.1e}); shift {shift_b:.3g} (registered {TH.T4_POLSIDE_SHIFT[v]}): {R.check(f'4.1 {v} pol-side shift', okb)}")
        say(f"   {'':40s} | bin side final cell, pol analyser 0 deg: { {k[0]: round(p, 6) for k, p in sorted(da['0'].items())} }, 45 deg: { {k[0]: round(p, 6) for k, p in sorted(da['45'].items())} }"
            if v != 'stay' else f"   {'':40s} | bin side: {len(da['0'])} (cell, direction) outcomes")
        say(f"   {'':40s} | bin-side shift {shift_a:.3g}" + (f" (registered {TH.T4_BINSIDE_SHIFT[v]}): {R.check(f'4.1 {v} bin-side shift', oka)}" if v in TH.T4_BINSIDE_SHIFT else " (not registered: the norm fails first)")
            + f"; norm^2 in phase / antiphase {nrm[0]:.12f} / {nrm[1]:.12f} (registered {TH.T4_NORM[v][0]}, {TH.T4_NORM[v][1]}): {R.check(f'4.1 {v} norm', okn)}"
            + f" -> {'PASS' if passes else 'FAIL'} (registered {'pass' if TH.T4_PASSES[v] else 'fail'}): {R.check(f'4.1 {v} verdict', okp)}")
        out[v] = dict(pol_side={f'{p}_{a}': x for (p, a), x in pb.items()}, pol_shift=shift_b, bin_shift=shift_a, norm=nrm, passes=passes)
    R.data['timers'] = out


def visibility(nh, nv):
    ps = []
    for phi in np.linspace(0, 2*math.pi, 8, endpoint=False):
        w = E.World(timer='label', sleep={S_CELL: (nh, nv)}, measure={10: [(0, math.pi/4, float(phi))]})
        ps.append(E.p_record(E.run(w, {((11, -1, E.H_, 0),): E.SQ2, ((11, -1, E.V_, 0),): E.SQ2}, 10), 0, '+'))
    return (max(ps) - min(ps))/(max(ps) + min(ps))


def part_interference():
    say("\n== 4.2 interference ==")
    v_eq, v_df = visibility(3, 3), visibility(3, 4)
    say(f"   label timers, two arms (H, V) through a sleep cell, recombined on a 45-deg analyser with a phase scan:")
    say(f"      arm timers 3 and 3: visibility {v_eq:.9f} (registered >= 1 - 1e-9): {R.check('4.2 equal timers', v_eq >= TH.T4_VIS_EQUAL_MIN)}")
    say(f"      arm timers 3 and 4: visibility {v_df:.9f} (plan < 0.2; mine 0): {R.check('4.2 unequal timers', v_df < TH.T4_VIS_DIFF_MAX)}"
        "   -> a whole-tick timer is a which-path record (stored, gravimeter with whole ticks kept unitary: 0.1247)")
    P = TH.T4_WALK
    psi0 = WK.packet(P['N'], P['th'], P['k0'], P['sigma'])
    a0 = WK.evolve(psi0, P['th'], P['T'])
    rows = []
    for eps in P['eps']:
        th1 = P['th']*(1 - eps)
        a1 = WK.evolve(psi0, th1, P['T'])
        ov = np.vdot(a0, a1)
        pred = (WK.energy(P['th'], P['k0']) - WK.energy(th1, P['k0']))*P['T']
        vis, ph = abs(ov), float(np.angle(ov))
        ok = vis >= TH.T4_WALK_VIS_MIN and abs(abs(ph)/abs(pred) - 1) <= TH.T4_WALK_PHASE_TOL
        say(f"   stay amplitude, arms with coin {P['th']} and {P['th']} x (1 - {eps:g}), {P['T']} ticks: visibility {vis:.6f} (>= {TH.T4_WALK_VIS_MIN}), phase {ph:+.5f} rad, "
            f"(E0 - E1) T = {pred:+.5f}, ratio {ph/pred:.5f} (within {TH.T4_WALK_PHASE_TOL:.0%}): {R.check(f'4.2 walk eps={eps:g}', ok)}")
        rows.append(dict(eps=eps, visibility=vis, phase=ph, predicted=float(pred)))
    say("      -> a slower clock written as a smaller stay amplitude gives a phase and keeps the fringe; written as skipped whole ticks it gives a record")
    R.data['interference'] = dict(label_equal=v_eq, label_unequal=v_df, walk=rows)


def part_chsh():
    say("\n== 4.3 CHSH with both packets passing sleeping cells ==")
    tab = {((10, -1, E.H_, 0), (12, +1, E.H_, 0)): E.SQ2, ((10, -1, E.V_, 0), (12, +1, E.V_, 0)): E.SQ2}
    res = {}
    for v, kw in (('label', dict(timer='label', sleep={8: 3, 14: 2})), ('occ', dict(timer='occ', sleep={8: 3, 14: 2})), ('stay', dict(coin={6: 0.3, 7: 0.3, 8: 0.3, 14: 0.4, 15: 0.4}))):
        def corr(a, b):
            br = E.run(E.World(measure={8: [(0, a, 0.0), (1, b, 0.0)]}, **kw), tab, 8)
            return sum(b_.p*(1 if dict(((r[1], r[2]) for r in b_.rec))[0] == dict(((r[1], r[2]) for r in b_.rec))[1] else -1) for b_ in br)
        a, a2, b, b2 = 0.0, math.pi/4, math.pi/8, -math.pi/8
        s = corr(a, b) + corr(a, b2) + corr(a2, b) - corr(a2, b2)
        res[v] = s
        txt = R.check(f'4.3 CHSH {v}', abs(s - TH.T4_CHSH) <= TH.T4_EXACT) if v != 'occ' else 'reported (no time-bin superposition here, so the flag never differs between settings)'
        say(f"   {NAMES[v]:40s}: S = {s:.9f} (2 sqrt 2 = {TH.T4_CHSH:.9f}): {txt}")
    R.data['chsh'] = res


def part_hom():
    say("\n== 4.4 two identical photons on a splitter cell (symmetrised table): coincidence ==")
    res = {}
    for T in (0.5, 0.6, 0.8):
        a, b = (9, +1, E.H_, 0), (11, -1, E.H_, 0)
        tab = {(a, b): E.SQ2, (b, a): E.SQ2}
        row = {}
        for one in (False, True):
            br = E.run(E.World(coin={10: math.acos(math.sqrt(T))}, one_intake=one), tab, 5)
            tot = sum(b_.p*E.norm2(b_.tab) for b_ in br)
            row[one] = sum(abs(amp)**2 for b_ in br for cfg, amp in b_.tab.items() if (cfg[0][0] - 10)*(cfg[1][0] - 10) < 0)/tot
        ok0, ok1 = abs(row[False] - TH.T4_HOM_FREE[T]) <= 1e-12, abs(row[True] - TH.T4_HOM_ONE[T]) <= 1e-12
        say(f"   T = {T}: no acceptance rule {row[False]:.6f} (registered {TH.T4_HOM_FREE[T]}): {R.check(f'4.4 HOM free T={T}', ok0)};  "
            f"'armed' cell takes one at a time {row[True]:.6f} (registered {TH.T4_HOM_ONE[T]}): {R.check(f'4.4 HOM one-at-a-time T={T}', ok1)}")
        res[T] = dict(free=row[False], one=row[True])
    say("      -> occupancy-keyed acceptance destroys bunching; 'armed' must not block a second boson")
    R.data['hom'] = res


def part_demand():
    say(f"\n== 4.5 where a superposed packet's T demand is drawn (demand cell 9 on Bob's side; Alice sets her analyser at tick 0; stop threshold {TH.T4_DEMAND_STOP_AT}, burn s = {TH.T4_BURN_S}) ==")
    settings = {'none': None, '0 deg': {0: [(1, 0.0, 0.0)]}, '45 deg': {0: [(1, math.pi/4, 0.0)]}}
    label = {'amp': 'amplitude form (cost = phase, no record)', 'expect_wait': 'expectation-sourced, stop = wait one tick', 'expect_reflect': 'expectation-sourced, stop = reflect',
             'record': 'record-sourced (burn + amplitude update)', 'record_noupdate': 'ablation: burn on the expectation, no update'}
    res = {}
    for v in ('amp', 'expect_wait', 'expect_reflect', 'record', 'record_noupdate'):
        d, extra = {}, ''
        for sname, meas in settings.items():
            br = E.run(E.World(demand=None if v == 'amp' else v, demand_cell=S_CELL, stop_at=TH.T4_DEMAND_STOP_AT, burn_s=TH.T4_BURN_S, measure=meas), bell_bins(), 10)
            d[sname] = E.marginal(br, 0)
            if v == 'record':
                pr = sum(b.p for b in br if any(r[0] == 'hit' for r in b.rec))
                extra += f" P(reflected | {sname}) = {pr:.9f};"
                res.setdefault('record_p_reflect', {})[sname] = pr
            res.setdefault('norm_' + v, {})[sname] = sum(b.p for b in br)
        shift = max(E.tv(d[a], d[b]) for a in d for b in d)
        reg = TH.T4_DEMAND_SHIFT[v]
        ok = abs(shift - reg) <= TH.T4_EXACT
        verdict = 'no signalling' if shift <= TH.T4_NOSIG else ('SIGNALS' if shift >= TH.T4_FAIL_MIN else 'small shift')
        say(f"   {label[v]:45s}: largest shift of Bob's (cell, direction) distribution {shift:.9f} (registered {reg}): {R.check(f'4.5 demand {v}', ok)} -> {verdict}.{extra}")
        res[v] = shift
    if 'record_p_reflect' in res:
        okp = all(abs(p - TH.T4_RECORD_P_REFLECT) <= TH.T4_EXACT for p in res['record_p_reflect'].values())
        say(f"   record-sourced: P(reflected) = {TH.T4_RECORD_P_REFLECT} whatever Alice does (registered): {R.check('4.5 record P(reflect)', okp)}")
    say("   plan: expectation-sourced demand with a stop threshold shifts Bob by up to 0.5: "
        + R.check('4.5 plan: expectation-sourced signals', min(res['expect_wait'], res['expect_reflect']) >= TH.T4_FAIL_MIN) + " (it signals; with reflection the shift is 1.0, larger than the plan's figure)")
    R.data['demand'] = res


def part_mirror():
    say("\n== 4.6 a stopped cell under the coin rule (rule A, f = 0: th = pi/2) ==")
    br = E.run(E.World(coin={S_CELL: math.pi/2}), {((11, -1, E.H_, 0),): 1.0}, 6)
    d = E.marginal(br, 0)
    back = sum(p for (x, dr), p in d.items() if dr == +1)
    say(f"   share turned back {back:.12f} (registered >= 1 - 1e-12; stored 1.000000000): {R.check('4.6 mirror', back >= TH.T4_MIRROR_MIN)} -> a stopped cell is a mirror in every branch; it holds nothing")
    R.data['mirror'] = back


if __name__ == '__main__':
    part_timers()
    part_interference()
    part_chsh()
    part_hom()
    part_demand()
    part_mirror()
    R.close()
