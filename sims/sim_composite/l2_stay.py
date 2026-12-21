"""L4: world S, the mover-preserving stay-amplitude hop (go/wait flag, go amplitude f; see l_pair.py).
Two bonds on opposite movers: 'tick' (same cell, phase Phi per tick) and 'cross' (phase Phi per crossing), Phi = phi f^n.

CHANGED AFTER THE FIRST ATTEMPT (which never finished; thresholds unchanged).  World S turned out to hold several states bound
at the contact, not one (seen in a scan of the gap, before any R).  POST-HOC choices, made before any R of world S was seen:
  * every localised state with 0.5 < E/2mf < 0.999 is followed and reported;
  * the registered comparisons use the 'primary' state = the one with the largest share of both flags in the low-band state |s>;
  * each system is run once, at the registered candidate power (tick n = 2, cross n = 0).  The other powers follow from the exact
    lattice identity R_n = R_c - (n - n_c) s E_b E_b'' / a_free at the same contact phase Phi(f0) (checked in the coin world,
    results/l1.txt), instead of separate runs whose Phi(f0) would differ by f0^(n - n_c).
  * m = 0.025 is run for the 'cross' bond only (time).
Writes results/l2.txt, l2.json."""
import math
import sys
import time

import numpy as np

import l_pair as P
import l_thresholds as TH
from l_common import Report

VAR = sys.argv[1] if len(sys.argv) > 1 else 'S'            # 'S': partner band at quasi-energy pi (first construction);  'S2': POST-HOC variant, partner band at 2 pi / 3
P.OMEGA0 = {'S': math.pi/2, 'S2': math.pi/3}[VAR]
R = Report({'S': 'l2', 'S2': 'l2b'}[VAR])
say = R.say
CANDIDATE, NS, EE = {'tick': 2, 'cross': 0}, 'nstar', 'e'
MASSES = {'tick': list(TH.MASSES), 'cross': list(TH.MASSES) + [TH.MASS_EXTRA]}


def system(m, rule, phi, U, L=None):
    """all localised bound states of one system; returns rows (primary first flagged)"""
    L, f, nc = L or TH.BOX[m], math.exp(-U), CANDIDATE[rule]
    thr, fr = 2*m*f, P.free_band(m, f, 'S', TH.DL)
    build = lambda K, ff, ph: P.W_stay(m, ff, K, ph*ff**nc, rule, L)
    out, n_ext = [], 0
    for E, v in P.scan_states(build(0.0, f, phi), 1, 0.5*thr, 0.999*thr):
        if P.tail_stay(v, L) > 1e-3:                        # not bound: spread over the box
            n_ext += 1
            continue
        p = P.Pair(build, 1, P.score_stay(L, f), f, phi, m, thr, state=(E, v), kfollow=2)
        b = p.band(TH.DL)
        kap = math.sqrt(max(1e-30, (m*f)**2 - (b['E']/2)**2))/f**2
        unit = b['s']*b['E']*b['Epp']/fr['a']                 # change of R per unit of n (exact identity)
        Rc = b['weight']*b['Epp']/fr['a']
        b.update(world=VAR, rule=rule, n=nc, m=m, phi=phi, U=U, f=f, L=L, Phi0=phi*f**nc, e=b['E']/thr, beta=1 - b['E']/thr, lorentz=b['inertia']*f**4/b['E'], w_over_E=b['weight']/b['E'],
                 a=b['weight']*b['Epp'], a_free=fr['a'], R=Rc, R_by_n={n: Rc - (n - nc)*unit for n in (0, 1, 2)}, nstar=nc + (Rc - 1)/unit if abs(unit) > 1e-12 else float('nan'),
                 box_lengths=L*kap, tail=P.tail_stay(p.v0, L), ss=P.ss_share(p.v0, L, f), min_overlap=p.min_overlap, score=p.score0, primary=False)
        out.append(b)
    if out:
        max(out, key=lambda b: b['ss'])['primary'] = True
    EXT[(rule, phi, m, U)] = n_ext
    return out


def show(b):
    return (f"E/2mf {b['e']:.5f}{' *' if b['primary'] else '  '} low-band share {b['ss']:.3f}: R = {b['R']:.5f}, inertia f^4/E {b['lorentz']:.4f}, weight/E {b['w_over_E']:.4f}, s {b['s']:.4f}, "
            f"power for R = 1: {b['nstar']:+.3f}; lengths {b['box_lengths']:.1f}, overlap {b['min_overlap']:.4f}")


WEAK_MS = (0.1,)            # POST-HOC, for time: the weak-field systems at m = 0.05 (registered) are not run; each scan there took minutes (results/l2_secondrun_stopped_weakfield_too_slow.txt)
EXT, OV_MIN = {}, 0.98      # extended states met in the gap per system; POST-HOC: a state is 'followed reliably' if its overlap stays >= 0.98
f0 = math.exp(-TH.U_OFF)
say(f"== L4 world {VAR}: go/wait flag per mover, go amplitude f (speed f^2), mover label kept;  U_off = {TH.U_OFF} ==")
if VAR == 'S2':
    say("   POST-HOC variant, built after world S failed (results/l2.txt): in world S the partner band sits at quasi-energy pi, so a pair of partner-band walkers")
    say("   (2 pi = 0) is resonant with an ordinary pair and the gap fills with extra contact-bound states.  Here the flag coin is exp(i w0) [[a, b], [-b, conj a]],")
    say("   w0 = pi/3: partner band at 2 pi/3, pairs of it at 4 pi/3, off resonance.  Price: the low band of a mover gets curvature cot(w0) f^2 (1 - f^2) at k = 0.")
    say("   Same thresholds as registered for world S; nothing here was registered for S2 itself.")
say("   free walker:  " + ';  '.join(f"m {m}: a/g = {P.free_band(m, f0, 'S', TH.DL)['a']:.5f}, / f0^4 = {P.free_band(m, f0, 'S', TH.DL)['a']/f0**4:.5f}" for m in MASSES['cross']))
for m, lim in TH.L4_FREE.items():
    v = abs(P.free_band(m, f0, 'S', TH.DL)['a']/f0**4 - 1)
    say(f"      |a_free / (g f0^4) - 1| at m = {m}: {v:.2e} (<= {lim:g}): {R.check(f'L4 free walker falls at f0^4, m {m}', v <= lim, 'mine')}")
rows = []
for rule in ('cross', 'tick'):
    for phi in TH.PHI['S-' + rule]:
        say(f"\n   bond '{rule}', phi {phi}, run at n = {CANDIDATE[rule]} (* = primary state):")
        for m in MASSES[rule]:
            t0 = time.time()
            st = system(m, rule, phi, TH.U_OFF)
            rows += st
            for b in st:
                say(f"      m {m:5.3f}  " + show(b))
            say(f"      m {m:5.3f}  [{len(st)} bound state(s); {EXT[(rule, phi, m, TH.U_OFF)]} unbound (box-wide) states met in the gap 0.5 < E/2mf < 0.999; {time.time() - t0:.0f} s]")
say(f"\n   weaker field, U_off = {TH.L4_WEAK_U}:")
for rule in ('cross', 'tick'):
    for phi in TH.PHI['S-' + rule]:
        for m in WEAK_MS:
            st = system(m, rule, phi, TH.L4_WEAK_U)
            rows += st
            for b in st:
                say(f"      '{rule}' phi {phi} m {m:5.3f}  " + show(b))
            say(f"      '{rule}' phi {phi} m {m:5.3f}  [{len(st)} bound state(s); {EXT[(rule, phi, m, TH.L4_WEAK_U)]} unbound states met in the gap]")
R.data['rows'] = rows
R.data['extended_in_gap'] = [dict(rule=k[0], phi=k[1], m=k[2], U=k[3], n=v) for k, v in EXT.items()]
prim = lambda rule, phi, m, U=TH.U_OFF: next((b for b in rows if b['rule'] == rule and b['phi'] == phi and b['m'] == m and b['U'] == U and b['primary'] and b['min_overlap'] >= OV_MIN), None)
nsys = len(EXT)
nprim = sum(1 for b in rows if b['primary'])
nrel = sum(1 for b in rows if b['primary'] and b['min_overlap'] >= OV_MIN)
nclean = sum(1 for b in rows if b['primary'] and b['min_overlap'] >= OV_MIN and abs(b['lorentz'] - 1) <= 0.02)
R.data['census'] = dict(systems=nsys, with_bound_state=nprim, followed_reliably=nrel, lorentz_within_2pc=nclean, bound_states=len(rows), unbound_in_gap=sum(EXT.values()))
say(f"\n== census: {nsys} systems; a bound state found in {nprim}; primary state followed reliably (overlap >= {OV_MIN}) in {nrel}; of those, inertia f^4/E within 2% of 1 in {nclean};  "
    f"{len(rows)} bound states in all, {sum(EXT.values())} unbound states met inside the gap ==")

say("\n== registered comparisons (primary state) ==")
for rule, lim, who in (('cross', TH.L4_CROSS_R0, 'mine'), ('tick', TH.L4_TICK_R2, 'plan')):
    nc, MS, passes = CANDIDATE[rule], MASSES[rule], []
    for phi in TH.PHI['S-' + rule]:
        rr = [prim(rule, phi, m) for m in MS]
        if any(r is None for r in rr):
            have = [r for r in rr if r is not None]
            say(f"   '{rule}' phi {phi}: no reliably followed bound state at m = {[m for m, r in zip(MS, rr) if r is None]}: {R.check(f'L4 {rule} n = {nc} universal, phi {phi}', False, who)}"
                + (';  where there is one: ' + ', '.join(f"m {r['m']}: R = {r['R']:.4f}, inertia f^4/E = {r['lorentz']:.4f}" for r in have) if have else ''))
            passes.append(False)
            continue
        d, lo = [abs(r['R'] - 1) for r in rr], [abs(r['lorentz'] - 1) for r in rr]
        ok = all(abs(prim(rule, phi, m)['R'] - 1) <= v for m, v in lim.items() if m in MS)
        dec = all(d[i + 1] < d[i] for i in range(len(d) - 1))
        passes.append(ok and dec)
        say(f"   '{rule}' phi {phi}, n = {nc}: |R - 1| = {', '.join(f'{x:.2e}' for x in d)} over m = {MS} (limits {lim}): {R.check(f'L4 {rule} n = {nc} universal, phi {phi}', ok, who)}; "
            f"decreasing: {R.check(f'L4 {rule} n = {nc} residual decreases with m, phi {phi}', dec, who)}; local exponents {', '.join(f'{math.log(d[i]/d[i + 1])/math.log(2):.2f}' for i in range(len(d) - 1))}")
        say(f"      |inertia f0^4 / E - 1| = {', '.join(f'{x:.2e}' for x in lo)} (<= {TH.L4_LORENTZ_M01} at m = 0.1): {R.check(f'L4 {rule} Lorentz check at m = 0.1, phi {phi}', lo[MS.index(0.1)] <= TH.L4_LORENTZ_M01, 'mine')}; "
            f"decreasing: {R.check(f'L4 {rule} Lorentz residual decreases with m, phi {phi}', all(lo[i + 1] < lo[i] for i in range(len(lo) - 1)), 'mine')}")
        say(f"      power that would give R = 1: {', '.join(f'{r[NS]:+.3f}' for r in rr)};  E/2mf: {', '.join(f'{r[EE]:.4f}' for r in rr)}")
    R.data[f'{rule}_passes'] = bool(all(passes))
for phi in TH.PHI['S-cross']:
    if any(prim('cross', phi, m) is None for m in TH.MASSES):
        say(f"   'cross' phi {phi}, n = 1: not evaluated (no reliably followed state at some m): {R.check(f'L4 cross n = 1: R = 1 - s, phi {phi}', False, 'mine')}")
        continue
    dv = [abs(prim('cross', phi, m)['R_by_n'][1] - (1 - prim('cross', phi, m)['s'])) for m in TH.MASSES]
    say(f"   'cross' phi {phi}, n = 1 (by the identity): |R - (1 - s)| = {', '.join(f'{x:.4f}' for x in dv)} (<= {TH.L4_CROSS_R1_TOL}): {R.check(f'L4 cross n = 1: R = 1 - s, phi {phi}', max(dv) <= TH.L4_CROSS_R1_TOL, 'mine')}")
say("   weak field at m = 0.05: not run (time); those registered comparisons are not evaluated")
say("   'tick' slopes in n: not a test any more (R_n is now derived from the identity; registered check dropped, counted as not evaluated)")
p1, p2 = TH.PHI['S-tick']
if prim('tick', p1, 0.05) and prim('tick', p2, 0.05):
    v = abs(prim('tick', p1, 0.05)['nstar'] - prim('tick', p2, 0.05)['nstar'])
    say(f"   'tick': power that would give R = 1 at m = 0.05: phi {p1}: {prim('tick', p1, 0.05)['nstar']:+.3f}, phi {p2}: {prim('tick', p2, 0.05)['nstar']:+.3f}; split {v:.3f} (>= {TH.L4_TICK_NSTAR_SPLIT}): "
        f"{R.check('L4 tick: best power depends on binding strength', v >= TH.L4_TICK_NSTAR_SPLIT, 'mine')}")
say(f"   'tick' n = 2 passes the plan's criterion at both phi: {R.data['tick_passes']}  (mine: expected to fail: {R.check('L4 mine: tick n = 2 fails beyond Born level', not R.data['tick_passes'], 'mine')})")
for rule in ('cross', 'tick'):
    for phi in TH.PHI['S-' + rule]:
        for m in WEAK_MS:
            bw, b0 = prim(rule, phi, m, TH.L4_WEAK_U), prim(rule, phi, m)
            if bw is None or b0 is None:
                say(f"   weak field '{rule}' phi {phi} m {m}: no reliably followed bound state in one of the two fields: {R.check(f'L4 weak field {rule}, phi {phi} m {m}', False, 'mine')}")
                continue
            if rule == 'cross':
                say(f"   weak field 'cross' phi {phi} m {m}: |R - 1| = {abs(bw['R'] - 1):.2e} (<= {TH.L4_WEAK_CROSS}): {R.check(f'L4 weak field cross universal, phi {phi} m {m}', abs(bw['R'] - 1) <= TH.L4_WEAK_CROSS, 'mine')}   (at U_off {TH.U_OFF}: {abs(b0['R'] - 1):.2e})")
            else:
                say(f"   weak field 'tick' phi {phi} m {m}: R = {bw['R']:.5f} (E/2mf {bw['e']:.4f}) against {b0['R']:.5f} (E/2mf {b0['e']:.4f}) at U_off {TH.U_OFF}: shift {abs(bw['R'] - b0['R']):.4f} (>= {TH.L4_WEAK_TICK_SHIFT}): "
                    f"{R.check(f'L4 weak field tick: R depends on field strength, phi {phi} m {m}', abs(bw['R'] - b0['R']) >= TH.L4_WEAK_TICK_SHIFT, 'mine')}")
pr = [b for b in rows if b['primary']] or [dict(box_lengths=float('nan'))]
bl = min(b['box_lengths'] for b in pr)
if rows:
  say(f"   box (primary states): smallest half-width in decay lengths {bl:.1f} (>= {TH.BOX_MIN_LENGTHS}): {R.check('L4 box >= 7 decay lengths', bl >= TH.BOX_MIN_LENGTHS)};  smallest overlap while following {min(b['min_overlap'] for b in rows):.4f}; "
    f"largest tail {max(b['tail'] for b in rows):.0e}; largest |E(K) - E(-K)| {max(b['sym'] for b in rows):.0e}")
oth = [b for b in rows if not b['primary'] and b['U'] == TH.U_OFF]
if oth:
    say(f"   other bound states at U_off {TH.U_OFF}: {len(oth)};  |R - 1| at the candidate power between {min(abs(b['R'] - 1) for b in oth):.3f} and {max(abs(b['R'] - 1) for b in oth):.3f};  "
        f"|inertia f^4/E - 1| between {min(abs(b['lorentz'] - 1) for b in oth):.3f} and {max(abs(b['lorentz'] - 1) for b in oth):.3f}")
R.data['fixes_world_A'] = dict(cross=R.data['cross_passes'], tick=R.data['tick_passes'])
R.close()
