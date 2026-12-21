"""Test 1 (run fourth): kinematics.  The walk (stay amplitude) against an additive tick budget (a tick is either a
hop or a clock tick, which is what a whole-tick movement timer does).
Writes results/t1.txt, results/t1.json, results/t1_curves.npz."""
import math
import os

import mpmath as mp
import numpy as np

import sm_inputs as IN
import sm_thresholds as TH
import sm_walk as WK
from sm_common import Report, RES

R = Report('t1')
say = R.say


def measure(m, k0, N, sigma):
    psi = WK.evolve(WK.packet(N, m, k0, sigma), m, 500)
    c1 = WK.centroid(psi)
    v = (WK.centroid(WK.evolve(psi, m, 1500)) - c1)/1500
    en = -float(np.angle(np.vdot(psi, WK.step(psi, m))))
    tc = 40
    clock = -float(np.angle(np.vdot(WK.translate(psi, v*tc), WK.evolve(psi, m, tc))))/tc
    return v, en, clock


def part_posthoc(m):
    """POST-HOC (added after the registered run missed four tolerances): separate the two causes of the misses."""
    say("   POST-HOC, after the registered rows above missed (first run kept in results/t1_firstrun.txt).  Two causes, separated here:")
    say("   (i) packet width: sigma = 80 cells means a momentum spread 1/(2 sigma) = 0.006, not small against k = 0.02, and v(k) is curved there.  Same test, sigma = 600 (65536 cells):")
    rows = []
    for k0 in TH.T1_KS:
        v, en, clock = measure(m, k0, 65536, 600.0)
        vl = float(WK.velocity(m, k0))
        gam = 1/math.sqrt(1 - v*v)
        rows.append(dict(k=k0, v=v, v_over_lattice=v/vl, v_over_sr=v/(k0/math.hypot(k0, m)), burn_ratio=en/(gam*m), clock_ratio=clock/(m/gam)))
        say(f"       k = {k0:4.2f}: speed / lattice dispersion = {v/vl:.6f};  speed / [k/sqrt(k^2+m^2)] = {rows[-1]['v_over_sr']:.6f};  E / (gamma m) = {rows[-1]['burn_ratio']:.5f};  clock / (m/gamma) = {rows[-1]['clock_ratio']:.5f}")
    say("   (ii) lattice correction: what remains grows with k and is of order k^2 (gamma is steep near v = 1).  Exact dispersion at the same speed with cells half and a quarter the size (m and k scaled together):")
    scal = []
    for sc in (1, 2, 4):
        mm_, kk = m/sc, 0.3/sc
        e, v = float(WK.energy(mm_, kk)), float(WK.velocity(mm_, kk))
        gam = 1/math.sqrt(1 - v*v)
        scal.append(dict(m=mm_, k=kk, burn=e/(gam*mm_) - 1, clock=(e - kk*v)/(mm_/gam) - 1))
        say(f"       m = {mm_:.4f}, k = {kk:.3f}: E / (gamma m) - 1 = {scal[-1]['burn']:+.2e};  clock / (m/gamma) - 1 = {scal[-1]['clock']:+.2e}")
    say(f"       each halving cuts both by {scal[0]['burn']/scal[1]['burn']:.2f} and {scal[1]['burn']/scal[2]['burn']:.2f} (4 = second order in cell size).  So: burn rate = gamma m and clock = 1/gamma hold up to a")
    say("       correction of order (a/lambda)^2, 1.5% at k = 0.3 where I registered 1%; my tolerance ignored the steepness of gamma at v = 0.986.  Not a failure of the rule at physical k.")
    return dict(narrow=rows, scaling=scal)


def main():
    m, N, sigma = TH.T1_M, 16384, 80.0
    say(f"== 1.1 wave packets under the coin rule, rest phase m = {m} per tick, uniform plentiful T (f = 1); {N} cells, 2000 ticks ==")
    say("   k (phase/cell) | speed measured | lattice dispersion | k/sqrt(k^2+m^2) | phase per tick E | E / (gamma m) | clock phase per tick at the packet | / (m/gamma) | E - [(E - kv) + kv]")
    rows, ok = [], dict(vl=True, vs=True, burn=True, clock=True, split=True)
    for k0 in TH.T1_KS:
        psi = WK.evolve(WK.packet(N, m, k0, sigma), m, 500)
        c1 = WK.centroid(psi)
        psi2 = WK.evolve(psi, m, 1500)
        v = (WK.centroid(psi2) - c1)/1500
        en = -float(np.angle(np.vdot(psi, WK.step(psi, m))))
        tc = 40
        clock = -float(np.angle(np.vdot(WK.translate(psi, v*tc), WK.evolve(psi, m, tc))))/tc
        gam = 1/math.sqrt(1 - v*v)
        split = en - (clock + (en - clock))
        hop = en - clock                                   # = k v: the part of the phase that goes with the hops
        row = dict(k=k0, v=v, v_lattice=float(WK.velocity(m, k0)), v_sr=k0/math.hypot(k0, m), E=en, burn_ratio=en/(gam*m), clock=clock, clock_ratio=clock/(m/gam), hop_over_kv=hop/(k0*v))
        rows.append(row)
        ok['vl'] &= abs(v/row['v_lattice'] - 1) <= TH.T1_V_LATTICE_TOL
        ok['vs'] &= abs(v/row['v_sr'] - 1) <= TH.T1_V_SR_TOL
        ok['burn'] &= abs(row['burn_ratio'] - 1) <= TH.T1_BURN_TOL
        ok['clock'] &= abs(row['clock_ratio'] - 1) <= TH.T1_CLOCK_TOL
        ok['split'] &= abs(split) <= TH.T1_SPLIT_EXACT
        say(f"   {k0:5.2f}          | {v:.6f}       | {row['v_lattice']:.6f}           | {row['v_sr']:.6f}        | {en:.6f}         | {row['burn_ratio']:.5f}       | {clock:.6f}"
            f"                           | {row['clock_ratio']:.5f}     | {split:.1e}   (hop part / k v = {row['hop_over_kv']:.5f})")
    say(f"   speed against the lattice dispersion within {TH.T1_V_LATTICE_TOL:.1%}: {R.check('1.1 speed vs lattice', ok['vl'])};  against k/sqrt(k^2 + m^2) within {TH.T1_V_SR_TOL:.0%}: {R.check('1.1 speed vs SR', ok['vs'])}")
    say(f"   burn rate = gamma m within {TH.T1_BURN_TOL:.0%}: {R.check('1.1 burn rate', ok['burn'])};  internal clock = 1/gamma within {TH.T1_CLOCK_TOL:.0%}: {R.check('1.1 clock rate', ok['clock'])}")
    say(f"   split E = sleep part + hop part: {R.check('1.1 split identity', ok['split'])} -- it is an identity (E = [E - k v] + k v); it cannot fail and tests nothing.  What carries content is that the")
    say("      sleep part comes out as m/gamma, and that follows from the dispersion, not from the bookkeeping")
    posthoc = part_posthoc(m)
    ph = WK.packet(N, 0.0, 0.3, sigma)
    c1 = WK.centroid(ph)
    vph = (WK.centroid(WK.evolve(ph, 0.0, 1000)) - c1)/1000
    eph = -float(np.angle(np.vdot(ph, WK.step(ph, 0.0))))
    say(f"   photon (m = 0, k = 0.3): speed {vph:.12f} (registered 1 within 1e-9): {R.check('1.1 photon speed', abs(vph - 1) <= TH.T1_PHOTON_V_TOL)};  phase per hop {eph:.6f} rad = k -> a hop costs k/2 pi = a/lambda rotations")

    say("\n== 1.2 low speed: additive tick budget against the walk ==")
    say("   additive budget (each tick is either a hop or a clock tick; deterministic movement timer), 1e6 ticks:")
    add = []
    for v in (0.5, 0.1, 0.01, 0.001):
        acc, clockticks = 0.0, 0
        for _ in range(1_000_000):
            acc += v
            if acc >= 1.0:
                acc -= 1.0
            else:
                clockticks += 1
        rate = clockticks/1e6
        add.append(dict(v=v, rate=rate))
        say(f"      v = {v:5.3f}: clock rate {rate:.6f} (1 - v = {1 - v:.6f}; sqrt(1 - v^2) = {math.sqrt(1 - v*v):.6f})")
    v10 = IN.CHOU_SPEED/IN.C
    Tn = 10**13
    hops = int(v10*Tn)                                      # exact count of the same automaton over 1e13 ticks (not stepped)
    shift_add = hops/Tn
    ratio_add = shift_add/(v10*v10/2)
    say(f"      at 10 m/s (v/c = {v10:.4e}): clock shift {shift_add:.4e} against the relativistic {v10*v10/2:.3e}: ratio {ratio_add:.3e} (plan 6e7; registered 5.996e7 within 1%): "
        f"{R.check('1.2 additive budget at 10 m/s', abs(ratio_add/TH.T1_ADDITIVE_RATIO[0] - 1) <= TH.T1_ADDITIVE_RATIO[1])}")
    say("      Chou et al. 2010 [looked up] saw the relativistic shift at relative speeds below 10 m/s, at the 1e-16 level -> the additive budget is ruled out by about 7 decades.")
    say("      (The paper shows agreement with the relativistic formula at those speeds; it does not itself claim smoothness.)")
    mp.mp.dps = 60
    mm = mp.mpf(m)

    def walk_shift(v):
        v = mp.mpf(v)
        k = mp.findroot(lambda kk: mp.cos(mm)*mp.sin(kk)/mp.sin(mp.acos(mp.cos(mm)*mp.cos(kk))) - v, v*mp.tan(mm))
        e = mp.acos(mp.cos(mm)*mp.cos(k))
        return 1 - (e - k*v)/mm
    r10 = float(walk_shift(v10)/(mp.mpf(v10)**2/2))
    vs = np.logspace(-9, -2, 29)
    rs = np.array([float(walk_shift(v)/(mp.mpf(v)**2/2)) for v in vs])
    say(f"   walk (exact dispersion, 60 digits): clock shift / (v^2/2) at 10 m/s = {r10:.6f} (tan(m)/m = {math.tan(m)/m:.6f}; registered 1 within 1%): "
        f"{R.check('1.2 walk at 10 m/s', abs(r10 - TH.T1_WALK_LOWSPEED[0]) <= TH.T1_WALK_LOWSPEED[1])}")
    say(f"      over v/c = 1e-9 .. 1e-2 the ratio stays between {rs.min():.6f} and {rs.max():.6f}: smooth, no kink or staircase.  The offset tan(m)/m - 1 = m^2/3 is the lattice")
    say("      correction to the inertial mass (1e-39 for a proton with Planck cells, stored rule 31), the same at every speed.")
    R.data.update(posthoc=posthoc, packets=rows, photon=dict(v=vph, E=eph), additive=add, additive_10ms=dict(shift=shift_add, ratio=ratio_add), walk_10ms_ratio=r10, walk_scan=dict(v=vs.tolist(), ratio=rs.tolist()))
    vv = np.linspace(0, 0.99, 100)
    np.savez(os.path.join(RES, 't1_curves.npz'), v=vv, sr=np.sqrt(1 - vv**2), additive=1 - vv, pk_v=np.array([r['v'] for r in rows]), pk_clock=np.array([r['clock']/m for r in rows]),
             pk_burn=np.array([r['E']/m for r in rows]), scan_v=vs, scan_ratio=rs, add_v=np.array([a['v'] for a in add]), add_rate=np.array([a['rate'] for a in add]))
    R.close()


if __name__ == '__main__':
    main()
