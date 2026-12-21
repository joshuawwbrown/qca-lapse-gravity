"""L1-L3: band derivatives for the pair on the even sublattice: gravity off (f = 1), coin world and world A at U_off.
Writes results/l1.txt, l1.json."""
import math

import numpy as np

import l_pair as P
import l_thresholds as TH
from l_common import Report

R = Report('l1')
say = R.say
f0 = math.exp(-TH.U_OFF)
MS = list(TH.MASSES) + [TH.MASS_EXTRA]


def pair(m, world, bond, n, phi, f, guess=None, M=None, window=(0.05, 1 - 1e-9), dl=TH.DL):
    M = M or TH.BOX[m]
    p = P.Pair(lambda K, ff, ph: P.W_even(m, ff, world, K, ph*ff**n, bond, M), 2, P.score_even(M), f, phi, m, 2*m*f, guess=guess, window=window)
    if not p.found:
        return None
    b = p.band(dl)
    c = f*f if world == 'A' else 1.0
    kap = math.sqrt(max(1e-30, (m*f)**2 - (b['E']/2)**2))/c
    b.update(world=world, bond=bond, n=n, m=m, phi=phi, f=f, M=M, beta=1 - b['E']/(2*m*f), lorentz=b['inertia']*c*c/b['E'], w_over_E=b['weight']/b['E'],
             a=b['weight']*b['Epp'], box_lengths=M*kap, tail=P.tail_even(p.v0, M), min_overlap=p.min_overlap, score=p.score0, scanned=p.scanned)
    return b


# ---------------------------------------------------------------- L1 gravity off
say(f"== L1 gravity off (f = 1): is the bound pair's inertia its energy?  bond 'opp' = same cell, opposite movers; 'all' = K4's bond ==")
say("   (K curvature by Richardson from steps 0.05 m and 0.1 m; box half-width M cells; 'lengths' = half-width / decay length)")
g_off, guess = [], {}
for bond, phi in [('opp', ph) for ph in TH.PHI['coin']] + [('all', TH.PHI['K4'][0])]:
    for m in MS:
        b = pair(m, 'coin', bond, 0, phi, 1.0, guess.get((bond, phi)))
        if b is None:
            say(f"   bond {bond} phi {phi} m {m}: no bound state in the gap")
            continue
        guess[(bond, phi)] = b['E']/2                         # next m is half this one
        g_off.append(b)
        say(f"   bond {bond:3s} phi {phi:3.1f} m {m:5.3f}: E_b/2m = {b['E']/(2*m):.6f} (continuum cos(phi/2) = {math.cos(phi/2):.6f}), s = {b['s']:.5f} (continuum {phi/2*math.tan(phi/2):.5f}), "
            f"inertia/energy = {b['lorentz']:.6f}, weight/energy (m dE/dm / E) = {b['w_over_E']:.6f};  lengths {b['box_lengths']:.1f}, tail {b['tail']:.0e}, |E(K) - E(-K)| {b['sym']:.0e}, overlap >= {b['min_overlap']:.6f}")
R.data['gravity_off'] = g_off
say("\n   registered comparisons")
sel = lambda bond, phi: [b for b in g_off if b['bond'] == bond and b['phi'] == phi]
expo = {}
for phi in TH.PHI['coin']:
    rows = sel('opp', phi)
    d = [abs(b['lorentz'] - 1) for b in rows]
    v = next(abs(b['lorentz'] - 1) for b in rows if b['m'] == 0.1)
    say(f"   opp phi {phi}: |inertia/energy - 1| at m = 0.1: {v:.2e} (<= {TH.L1_OPP_M01[phi]:g}): {R.check(f'L1 valid bond at m = 0.1, phi {phi}', v <= TH.L1_OPP_M01[phi], 'plan' if phi == 0.6 else 'mine')}")
    ex = [math.log(d[i]/d[i + 1])/math.log(2) for i in range(len(d) - 1)]
    expo[phi] = ex
    say(f"      over m = {', '.join(str(b['m']) for b in rows)}: {', '.join(f'{x:.2e}' for x in d)}; shrinking at every halving: {R.check(f'L1 residual shrinks with m, phi {phi}', all(d[i + 1] < d[i] for i in range(len(d) - 1)))};  local exponents {', '.join(f'{x:.2f}' for x in ex)}")
    b05 = next(b for b in rows if b['m'] == 0.05)
    v = abs(b05['E']/(2*0.05) - math.cos(phi/2))
    say(f"      |E_b/2m - cos(phi/2)| at m = 0.05: {v:.5f} (<= {TH.L1_CONTINUUM}): {R.check(f'L1 continuum binding, phi {phi}', v <= TH.L1_CONTINUUM, 'mine')}")
rows = sel('all', TH.PHI['K4'][0])
d = [abs(b['lorentz'] - 1) for b in rows]
say(f"   K4 bond (control): |inertia/energy - 1| = {', '.join(f'{x:.4f}' for x in d)} over m = {', '.join(str(b['m']) for b in rows)} (every one >= {TH.L1_K4_MIN}): {R.check('L1 K4 bond fails the inertia check', len(d) > 0 and min(d) >= TH.L1_K4_MIN)}"
    + (f";  value at the smallest m / at m = 0.2 = {d[-1]/d[0]:.2f} (>= {TH.L1_K4_STAYS}): {R.check('L1 K4 failure does not shrink with m', d[-1] >= TH.L1_K4_STAYS*d[0], 'mine')}" if d else ''))
R.data['gravity_off_exponents'] = {str(k): v for k, v in expo.items()}

# ---------------------------------------------------------------- L2, L3 at U_off
free = {(w, m): P.free_band(m, f0, w, TH.DL) for w in ('coin', 'A') for m in MS}
rows, guess = [], {}
for world in ('coin', 'A'):
    say(f"\n== {'L2 coin world (coin m f, hop unslowed)' if world == 'coin' else 'L3 world A (staggered coin, hop f^2), contact keyed on the R/L labels'}, U_off = {TH.U_OFF}: "
        f"R = a_pair / a_free, contact phase phi f^n ==")
    for phi in TH.PHI[world]:
        for m in MS:
            fr = free[(world, m)]
            line = f"   phi {phi:3.1f} m {m:5.3f} (a_free/g = {fr['a']:.5f}):"
            for n in (0, 1, 2):
                b = pair(m, world, 'opp', n, phi, f0, guess.get((world, phi, n)))
                if b is None:
                    line += f"  n={n}: no bound state"
                    continue
                guess[(world, phi, n)] = b['E']/2
                b['R'], b['a_free'] = b['a']/fr['a'], fr['a']
                if world == 'coin' and n > 0:                # lattice identity: weight_n(phi) = weight_0(phi f0^n) - n s E_b
                    b0 = pair(m, world, 'opp', 0, phi*f0**n, f0, b['E'])
                    b['identity'] = abs(b['weight'] - (b0['weight'] - n*b['s']*b['E']))/b['E']
                rows.append(b)
                line += f"  n={n}: R = {b['R']:.5f} (beta {b['beta']:.4f}, s {b['s']:.4f}, weight/E {b['w_over_E']:.4f}, inertia c^2/E {b['lorentz']:.4f})"
            say(line)
        worst = min((b for b in rows if b['world'] == world and b['phi'] == phi), key=lambda b: b['box_lengths'])
        say(f"      smallest box in decay lengths {worst['box_lengths']:.1f} (m {worst['m']}, n {worst['n']}), largest tail {max(b['tail'] for b in rows if b['world'] == world and b['phi'] == phi):.0e}, "
            f"smallest overlap while following {min(b['min_overlap'] for b in rows if b['world'] == world and b['phi'] == phi):.6f}")
R.data['rows'], R.data['free'] = rows, [dict(world=w, m=m, **v) for (w, m), v in free.items()]
get = lambda world, phi, n, m: next((b for b in rows if b['world'] == world and b['phi'] == phi and b['n'] == n and b['m'] == m), None)
col = lambda world, phi, n, key: ', '.join(f'{get(world, phi, n, m)[key]:.4f}' for m in MS)

say("\n== registered comparisons, coin world ==")
for phi in TH.PHI['coin']:
    r0 = [get('coin', phi, 0, m) for m in MS]
    d = [abs(b['R'] - 1) for b in r0]
    ok = all(d[i] <= TH.L2_R0_MAX[m] for i, m in enumerate(MS))
    say(f"   phi {phi}, n = 0: |R - 1| = {', '.join(f'{x:.2e}' for x in d)} over m = {MS} (limits {[TH.L2_R0_MAX[m] for m in MS]}): {R.check(f'L2 n = 0 universal, phi {phi}', ok)}; "
        f"decreasing: {R.check(f'L2 n = 0 residual decreases with m, phi {phi}', all(d[i + 1] < d[i] for i in range(len(d) - 1)))}; local exponents {', '.join(f'{math.log(d[i]/d[i + 1])/math.log(2):.2f}' for i in range(len(d) - 1))}")
    for n, tol in ((1, TH.L2_R1_TOL), (2, TH.L2_R2_TOL)):
        dv = [abs(get('coin', phi, n, m)['R'] - (1 - n*get('coin', phi, n, m)['s'])) for m in MS]
        say(f"   phi {phi}, n = {n}: |R - (1 - {n} s)| = {', '.join(f'{x:.4f}' for x in dv)} (<= {tol}): {R.check(f'L2 n = {n}: R = 1 - {n} s, phi {phi}', max(dv) <= tol)};  "
            f"R = {col('coin', phi, n, 'R')}, s = {col('coin', phi, n, 's')}")
idn = max(b['identity'] for b in rows if 'identity' in b)
say(f"   lattice identity weight_n(phi) = weight_0(phi f0^n) - n s E_b: largest relative misfit {idn:.1e} (<= {TH.L2_IDENTITY:g}): {R.check('L2 lattice identity (code check)', idn <= TH.L2_IDENTITY, 'mine')}")
dv = max(abs(get('coin', 0.6, n, m)['R'] - v) for (m, n), v in TH.L2_SCRATCH.items())
say(f"   scratch values (phi 0.6, m 0.2 and 0.1, n 0..2) reproduced to {dv:.1e} (<= {TH.L2_SCRATCH_TOL:g}): {R.check('L2 scratch reproduced', dv <= TH.L2_SCRATCH_TOL, 'scratch')}")

say("\n== registered comparisons, world A ==")
dv = max(abs(get('A', 0.6, 1, m)['R'] - v) for m, v in TH.L3_SCRATCH_R1.items())
say(f"   scratch R(n = 1, phi 0.6) = 1.049, 1.013, 0.950 reproduced to {dv:.1e} (<= {TH.L3_SCRATCH_TOL:g}): {R.check('L3 scratch reproduced', dv <= TH.L3_SCRATCH_TOL, 'scratch')}")
nstar = {}
for phi in TH.PHI['A']:
    works = []
    for n in (0, 1, 2):
        d = [abs(get('A', phi, n, m)['R'] - 1) for m in (0.05, 0.025)]
        if max(d) <= TH.L3_WORKS:
            works.append(n)
    for m in MS:
        r = [get('A', phi, n, m)['R'] for n in (0, 1, 2)]
        nstar[(phi, m)] = float(np.interp(0.0, [-(r[0] - 1), -(r[1] - 1), -(r[2] - 1)], [0, 1, 2])) if r[0] >= 1 >= r[2] else (0 + (r[0] - 1)/(r[0] - r[1]) if r[0] < 1 else 2 + (r[2] - 1)/(r[1] - r[2]))
    say(f"   phi {phi}: powers that work (|R - 1| <= {TH.L3_WORKS} at m = 0.05 and 0.025): {works or 'none'}: {R.check(f'L3 no power of f works in world A, phi {phi}', not works)};  "
        f"power that would give R = 1 (interpolated/extrapolated on n = 0, 1, 2): {', '.join(f'{nstar[(phi, m)]:+.2f}' for m in MS)} over m = {MS}; "
        f"drift m 0.2 -> 0.05 = {abs(nstar[(phi, 0.2)] - nstar[(phi, 0.05)]):.2f} (>= {TH.L3_NSTAR_DRIFT}): {R.check(f'L3 would-be power drifts with m, phi {phi}', abs(nstar[(phi, 0.2)] - nstar[(phi, 0.05)]) >= TH.L3_NSTAR_DRIFT, 'mine')}")
    dv = abs(get('A', phi, 1, 0.025)['R'] - get('A', phi, 1, 0.05)['R'])
    say(f"      |R_1(m 0.025) - R_1(m 0.05)| = {dv:.4f} (>= {TH.L3_NO_CONVERGENCE}): {R.check(f'L3 misfit grows as m falls, phi {phi}', dv >= TH.L3_NO_CONVERGENCE, 'mine')};  "
        f"inertia f0^4 / E at n = 1: {col('A', phi, 1, 'lorentz')};  weight/E at n = 1: {col('A', phi, 1, 'w_over_E')}")
R.data['nstar_A'] = [dict(phi=k[0], m=k[1], nstar=v) for k, v in nstar.items()]
bl = min(b['box_lengths'] for b in rows + g_off)
say(f"\n   box: smallest half-width in decay lengths over all runs {bl:.1f} (>= {TH.BOX_MIN_LENGTHS}): {R.check('L1-L3 box >= 7 decay lengths', bl >= TH.BOX_MIN_LENGTHS)}")

# ---------------------------------------------------------------- POST-HOC (added after the first run, results/l1_firstrun.txt; nothing above was changed by it)
say("\n== POST-HOC checks and one extra scan (not registered) ==")
post = dict(box=[], identity=[], A_scan=[])
for world, n, m, phi in (('coin', 2, 0.2, 0.6), ('coin', 0, 0.1, 0.6), ('A', 1, 0.1, 0.6), ('A', 1, 0.05, 0.9)):
    b0 = get(world, phi, n, m)
    b1 = pair(m, world, 'opp', n, phi, f0, b0['E'], M=int(1.5*TH.BOX[m]))
    b1['R'] = b1['a']/free[(world, m)]['a']
    post['box'].append(dict(world=world, n=n, m=m, phi=phi, R=b0['R'], R_big=b1['R'], lengths=b0['box_lengths']))
    say(f"   box 1.5 x larger, world {world} n {n} m {m} phi {phi} (was {b0['box_lengths']:.1f} decay lengths): R {b0['R']:.6f} -> {b1['R']:.6f}, change {b1['R'] - b0['R']:+.1e}")
for dl in (1e-3, 3e-4):
    b = pair(0.1, 'coin', 'opp', 2, 0.9, f0, get('coin', 0.9, 2, 0.1)['E'], dl=dl)
    b0 = pair(0.1, 'coin', 'opp', 0, 0.9*f0**2, f0, b['E'], dl=dl)
    v = abs(b['weight'] - (b0['weight'] - 2*b['s']*b['E']))/b['E']
    post['identity'].append(dict(dl=dl, misfit=v))
    say(f"   lattice identity, m 0.1 phi 0.9 n 2, derivative step {dl:g}: misfit {v:.1e}  (falls with the step squared: finite-difference error, not a failure of the identity)")
say("   world A, n = 0, phi 0.6: R against m and field strength (box 25.6 / m; bound state taken in E_b/2mf > 0.9)")
for U in (0.02, 0.005, 0.00125):
    fU = math.exp(-U)
    line = f"      U_off {U:7.5f} (m/U ->):"
    for m in (0.1, 0.05, 0.025, 0.0125, 0.00625):
        p = P.Pair(lambda K, ff, ph: P.W_even(m, ff, 'A', K, ph, 'opp', int(round(25.6/m))), 2, P.score_even(int(round(25.6/m))), fU, 0.6, m, 2*m*fU, guess=0.956*m*fU, window=(0.9, 1 - 1e-9))
        b, fr = p.band(TH.DL), P.free_band(m, fU, 'A', TH.DL)
        post['A_scan'].append(dict(U=U, m=m, R=b['weight']*b['Epp']/fr['a'], s=b['s'], beta=1 - b['E']/(2*m*fU), lorentz=b['inertia']*fU**4/b['E'], overlap=p.min_overlap))
        line += f"  m {m:7.5f} (m/U {m/U:6.2f}): R {post['A_scan'][-1]['R']:.4f}"
    say(line)
sA = np.mean([r['s'] for r in post['A_scan']])
say(f"      for scale: 1 + 2 s = {1 + 2*sA:.3f} (coupling unslowed while light slows by f^2), 1 - 2 s = {1 - 2*sA:.3f}   (s averaged over the scan: {sA:.4f})")
p2 = P.Pair(lambda K, ff, ph: P.W_even(0.1, ff, 'A', K, ph, 'opp', 256), 2, P.score_even(256), math.exp(-0.00125), 0.6, 0.1, 0.2*math.exp(-0.00125), window=(0.5, 0.9))
if p2.found and p2.score0 > 0.02:
    b2 = p2.band(TH.DL)
    post['A_second_state'] = dict(U=0.00125, m=0.1, E_over_2mf=b2['E']/(0.2*math.exp(-0.00125)), w_over_E=b2['weight']/b2['E'], score=p2.score0, tail=P.tail_even(p2.v0, 256))
    say(f"   world A, U_off 0.00125, m 0.1, phi 0.6: a second state bound at the contact, E/2mf = {post['A_second_state']['E_over_2mf']:.4f}, weight at r = 0 {p2.score0:.3f}, "
        f"weight/energy = {post['A_second_state']['w_over_E']:.1f} (its energy is set by the stagger angle, not by the mass)")
R.data['post_hoc'] = post
R.close()
