"""sim_edge5 driver 1: exact density-matrix runs of the item-8 walk gravimeter (gravity through theta(x)) with burns.
Ring made large enough (n >= 2 (2T + packet)) that nothing kicked to light speed reaches the seam.
Each row: burn-induced shift of the raw fringe at g, at g = 0 (exact slice solver, or the DM where stated) and of
the gravity phase (their difference).  Appends to results/dm_runs.json after every row."""
import json
import math
import os
import sys
import time

import numpy as np

import gm5
from gm5 import BASE as B

OUT = os.path.join(gm5.RES, 'dm_runs.json')
ROWS = json.load(open(OUT)) if os.path.exists(OUT) else {}


def run(tag, n=2048, th=B['theta0'], kap=B['kappa'], T=B['T'], g=B['g'], sd=B['sigma0'], R0=B['R0'], power=1.0, order=0, every=1, phase=0,
        s=1.0, dm_g0=False, xc=None, Farr=None, kern='gauss'):
    if tag in ROWS:
        return ROWS[tag]
    t0 = time.time()
    xc = n/2 if xc is None else xc
    if Farr is None:
        F = gm5.burn_factor(n, B['b'], B['sm'], R0)
        d = np.minimum(np.arange(n), n - np.arange(n))/s
        Farr = np.array([F(float(x)) for x in d])**(power/s**2)
    Fe = Farr**every if every > 1 else Farr
    r = gm5.measure(n, th, kap, T, g, sd, xc, Fe, order, every, phase, with_g0=False)
    r['exp_pred'] /= every                                      # measure() sums ln F^every over every tick
    C0, _, _, _ = gm5.gravimeter(n, T, th, kap, 0.0, sd, xc)
    Cg, _, _, _ = gm5.gravimeter(n, T, th, kap, g, sd, xc)
    r['grav_noburn'] = float(np.angle(Cg*np.conj(C0)))
    ref, _ = gm5.eikonal.gravity_phase(th, g, xc, xc, kap, T)
    r['eikonal'] = ref
    if every == 1:
        b0, c0 = gm5.slice_g0(n, th, kap, T, sd, Farr, order=order, band='walk')
        r['shift_0_slice'] = float(np.angle(b0/c0))
        r['slice_noburn_check'] = abs(abs(c0) - abs(C0))
    if dm_g0 or every > 1:
        B0 = gm5.dm_walk(n, th, kap, T, 0.0, sd, xc, Fe, order, every, phase)
        r['shift_0_dm'] = float(np.angle(B0*np.conj(C0)))
    r['shift_0'] = r.get('shift_0_dm', r.get('shift_0_slice'))
    r['grav_shift'] = r['shift_g'] - r['shift_0']
    r.update(tag=tag, R0=R0, power=power, s=s, kern=kern, runtime=time.time() - t0)
    ROWS[tag] = r
    json.dump(ROWS, open(OUT, 'w'), indent=1)
    print(f"{tag:28s} n={n} th={th} kap={kap:.4f} T={T} g={g:.3e} R0={R0*s:.2f} 1-Fsat={r['one_minus_Fsat']:.3e} order={order} every={every}: "
          f"shift_g {r['shift_g']:+.4e} shift_0 {r['shift_0']:+.4e}" + (f" (dm {r['shift_0_dm']:+.4e} slice {r.get('shift_0_slice', float('nan')):+.4e})" if 'shift_0_dm' in r else '')
          + f" grav_shift {r['grav_shift']:+.4e}; grav_noburn {r['grav_noburn']:+.5f} (eik {ref:+.5f}); exp {r['exp_meas']:.5f}/{r['exp_pred']:.5f}={r['exp_meas']/r['exp_pred']:.4f}; "
          f"vis0 {r['vis_noburn']:.4f}; sep {r['max_sep']:.1f}  [{r['runtime']:.0f} s]", flush=True)
    return r


stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
if stage in ('all', '1'):
    run('registered_n1024', n=1024, xc=560.0, dm_g0=True)             # the sim_edge4 run itself (seam reachable)
    run('base', dm_g0=True)
    run('base_n2560', n=2560, dm_g0=True)
    run('order1', order=1, dm_g0=True)
    for e in (2, 4):
        run(f'every{e}', every=e)
    for k in (0.12, 0.03, 0.015):
        run(f'kappa{k}', kap=k)
    for gg in (2e-4, 5e-5, 2.5e-5):
        run(f'g{gg}', g=gg)
    for p in (0.5, 0.25):
        run(f'power{p}', power=p)
    for R in (1.5, 6.0, 12.0):
        run(f'R0_{R}', R0=R)
if stage in ('all', '2'):
    # diffusive refinement: cell -> cell/s, tick -> tick/s^2.  Schroedinger-level numbers (kappa g T^2, exponent, hbar/m) fixed; v/c, q/mc, gT/c ~ 1/s
    for s in (0.5, 0.75, 1.5):
        n = {0.5: 1024, 0.75: 1536, 1.5: 3584}[s]      # light cone 2T' = 800 s^2 grows faster than the packet: ring sized for it
        run(f'scale{s}', n=n, kap=B['kappa']/s, T=int(round(B['T']*s*s)), g=B['g']/s**3, sd=B['sigma0']*s, s=s)
if stage in ('3',):
    s = 2.0
    run(f'scale{s}', n=4096, kap=B['kappa']/s, T=int(round(B['T']*s*s)), g=B['g']/s**3, sd=B['sigma0']*s, s=s)

if stage == 'p':            # priority order after the VM restart (rows already done are skipped)
    for s in (0.5, 0.75):
        n = {0.5: 1024, 0.75: 1536}[s]
        run(f'scale{s}', n=n, kap=B['kappa']/s, T=int(round(B['T']*s*s)), g=B['g']/s**3, sd=B['sigma0']*s, s=s)
    run('kappa0.03', kap=0.03)
    run('g5e-05', g=5e-5)
    run('power0.5', power=0.5)
    run('kappa0.12', kap=0.12)
    s = 1.5
    run(f'scale{s}', n=3584, kap=B['kappa']/s, T=int(round(B['T']*s*s)), g=B['g']/s**3, sd=B['sigma0']*s, s=s)
    run('kappa0.015', kap=0.015)
    run('g0.0002', g=2e-4)
    run('power0.25', power=0.25)
    for R in (6.0, 1.5, 12.0):
        run(f'R0_{R}', R0=R)
    run('every4', every=4)
if stage == 'h':            # the post-hoc geometry of sim_edge4 (half kick, half gradient) on the large ring
    run('half_kick_half_gradient', kap=0.03, g=5e-5)
