"""K1: free fall on the 1D walk under five ways of applying the outflow tilt, three masses, two speeds.
Every fall is compared with the variant's own lattice eikonal bundled over the packet's momentum density.
Writes results/k1.txt, k1.json."""
import math

import numpy as np

import k_thresholds as TH
import k_walk as W
from k_common import Report

R = Report('k1')
say = R.say
P = TH.K1
g = P['g']


def variants(m):
    v = {
        'per rotation (clock: coin m f, hop f^2)': dict(clock=True, hop=True),
        'rest rotation only (coin m f, hop unslowed)': dict(clock=True),
        'explicit tilt, weight m per tick, no clock': dict(tilt=m),
        'per hop, signed, W = 1': dict(hop_tilt=P['hop_weights'][0]*m*g),
        'per hop, signed, W = 1000': dict(hop_tilt=P['hop_weights'][1]*m*g),
        'per hop, rectified, W = 1000': dict(hop_rect=P['hop_weights'][1]*m*g),
        'fixed per tick, weight 0.1': dict(tilt=P['w_fixed']),
        'clock + own-rotation tilt (double)': dict(clock=True, hop=True, tilt=m),
        'rectified running total (clock)': dict(clock=True, hop=True, rect=True),
    }
    return v


rows = []
f0 = math.exp(-P['U_off'])
say(f"== K1 1D walk, N = {P['N']}, T = {P['T']} ticks, U = {P['U_off']} + g (x - x0), g = {g:g}, packet sigma = {P['sigma']:.0f} cells; a = 2 x quadratic coefficient of the centroid ==")
say("   columns: a_wave / g,  a_eikonal / g (own lattice H, bundled over the packet's momenta),  wave / eikonal - 1,  |norm^2 - 1|")
for m in P['masses']:
    for kom in P['k_over_m']:
        k0 = kom*m
        say(f"\n   m = {m}, k0 = {k0:.5f} ({'at rest' if kom == 0 else 'moving towards the mass'})")
        for name, v in variants(m).items():
            ts, cs, nerr, q, dens = W.run_wave(m, k0, P, v)
            te, xe = W.eikonal_bundle(m, P, v, q, dens)
            aw, ae = W.accel(ts, cs)/g, W.accel(te, xe)/g
            v0 = np.polyfit(ts, cs, 2)[1]
            rel = aw/ae - 1 if abs(ae) > 1e-6 else float('nan')
            rows.append(dict(m=m, k_over_m=kom, variant=name, a_wave=aw, a_eik=ae, rel=rel, v0=v0, norm=nerr))
            say(f"      {name:46s} {aw:+.6f}  {ae:+.6f}  {rel:+.2e}  {nerr:.0e}   (v0 = {v0:+.5f})")
R.data['rows'] = rows
get = lambda m, kom, name: next(r for r in rows if r['m'] == m and r['k_over_m'] == kom and r['variant'].startswith(name))

say("\n== registered comparisons ==")
worst = max(abs(get(m, kom, 'per rotation')['rel']) for m in P['masses'] for kom in P['k_over_m'])
say(f"   per rotation (the clock): largest |wave / eikonal - 1| over 3 masses x 2 speeds = {worst:.1e} (plan <= 1e-3): {R.check('K1 own-rotation = eikonal', worst <= TH.K1_EIK_TOL)}")
for nm in ('rest rotation only', 'explicit tilt', 'fixed per tick', 'clock + own-rotation', 'rectified running'):
    w = max(abs(get(m, kom, nm)['rel']) for m in P['masses'] for kom in P['k_over_m'])
    say(f"   {nm}: largest |wave / own eikonal - 1| = {w:.1e} (reported; the eikonal is the variant's own)")
hop = max(abs(r['a_wave']) for r in rows if r['variant'].startswith('per hop'))
say(f"   per hop tilt (signed W = 1, 1000; rectified W = 1000; all masses and speeds): largest |a| / g = {hop:.1e} (plan <= 1e-3): {R.check('K1 per-hop tilt does nothing', hop <= TH.K1_HOP_MAX)}")
say("      its only effect is a constant momentum shift: v0 changes by " + ', '.join(f"{get(m, 0.0, 'per hop, signed, W = 1000')['v0']:+.2e} (m = {m})" for m in P['masses']) + " for W = 1000 at rest")
fr = get(0.05, 0.0, 'fixed per tick')['a_wave']/get(0.2, 0.0, 'fixed per tick')['a_wave']
say(f"   fixed per tick: a/g at rest = " + ', '.join(f"{get(m, 0.0, 'fixed per tick')['a_wave']:.4f} (m = {m})" for m in P['masses'])
    + f";  a(0.05) / a(0.2) = {fr:.4f} (plan ~ 1/E: {TH.K1_FIXED_RATIO[0]:.4f} within 1%): {R.check('K1 fixed tilt ~ 1/E', abs(fr/TH.K1_FIXED_RATIO[0] - 1) <= TH.K1_FIXED_RATIO[1])}")
dbl = [get(m, 0.0, 'clock + own-rotation')['a_wave']/get(m, 0.0, 'per rotation')['a_wave'] for m in P['masses']]
say(f"   clock + separate tilt, at rest: a / a(clock alone) = " + ', '.join(f'{d:.5f}' for d in dbl)
    + f" (plan 2.000 +- 0.002): {R.check('K1 double counting', all(abs(d - TH.K1_DOUBLE[0]) <= TH.K1_DOUBLE[1] for d in dbl))}")
rc = [get(m, 0.0, 'rectified running')['a_wave']/get(m, 0.0, 'per rotation')['a_wave'] for m in P['masses']]
say(f"   rectified running total, at rest: a / a(signed) = " + ', '.join(f'{d:.5f}' for d in rc)
    + f" (plan 0.500 +- 0.005): {R.check('K1 rectified half strength', all(abs(d - TH.K1_RECT[0]) <= TH.K1_RECT[1] for d in rc))}")
rcm = [get(m, P['k_over_m'][1], 'rectified running')['a_wave']/get(m, P['k_over_m'][1], 'per rotation')['a_wave'] for m in P['masses']]
dbm = [get(m, P['k_over_m'][1], 'clock + own-rotation')['a_wave']/get(m, P['k_over_m'][1], 'per rotation')['a_wave'] for m in P['masses']]
say(f"      moving packets (reported): rectified / signed = " + ', '.join(f'{d:.4f}' for d in rcm) + ";  double / clock = " + ', '.join(f'{d:.4f}' for d in dbm))

say("\n== universality of the per-rotation rule (reported; single-ray lines ADDED AFTER THE FIRST RUN, results/k1_firstrun.txt, because the") 
say("   packet's momentum spread, (sigma_k / m)^2 = " + ', '.join(f"{(0.5/P['sigma']/m)**2:.1e}" for m in P['masses']) + ", hides the mass dependence of the rule itself) ==")
for kom in P['k_over_m']:
    vals = [get(m, kom, 'per rotation') for m in P['masses']]
    say(f"   k0/m = {kom}: a_wave / (g f0^4) = " + ', '.join(f"{r['a_wave']/f0**4:.5f} (m = {r['m']}, v0 = {r['v0']:+.4f})" for r in vals))
vv = dict(clock=True, hop=True)
ray = {}
for m in P['masses']:
    for kom in P['k_over_m']:
        te, xe = W.eikonal_bundle(m, P, vv, np.array([kom*m]), np.array([1.0]))
        q = np.polyfit(te, xe, 2)
        ray[(m, kom)] = (2*q[0]/g/f0**4, q[1])
c = np.polyfit([m*m for m in P['masses']], [ray[(m, 0.0)][0] for m in P['masses']], 1)
say("   single ray at rest, a / (g f0^4): " + ', '.join(f"{ray[(m, 0.0)][0]:.5f} (m = {m})" for m in P['masses'])
    + f";  = {c[1]:.5f} {c[0]:+.3f} m^2  (plain walk at f = 1: 1 - m^2/3): free fall is universal up to the lattice term, which goes as (m x cell)^2")
km = P['k_over_m'][1]
say("   single ray moving, a / (g f0^4) against the continuum 1 - 3 (v/c)^2 with c = f0^2: "
    + ', '.join(f"{ray[(m, km)][0]:.4f} vs {1 - 3*(ray[(m, km)][1]/f0**2)**2:.4f} (m = {m})" for m in P['masses']))
ex = [get(m, 0.0, 'explicit tilt')['a_wave']/get(m, 0.0, 'rest rotation only')['a_wave'] for m in P['masses']]
say("   explicit tilt of weight m (no clock) / clock on the coin alone, at rest: " + ', '.join(f'{d:.4f}' for d in ex)
    + f"  (f0 = {f0:.4f}: the same force m g f0; only the inertia differs, m against m f0) -> the separate tilt is the clock gradient")
say("   NOTE on the double-counting line: 2.0036 at m = 0.05 is outside the registered +-0.002.  The variant's own eikonal reproduces it (wave / eikonal - 1 < 1e-4):")
say("      the tilt acts as (1 - v^2)^(3/2) and the clock as 1 - 3 v^2 over the packet's momentum spread, which adds 1.5 (sigma_k / m)^2 = "
    + ', '.join(f"{1.5*(0.5/P['sigma']/m)**2:.4f}" for m in P['masses']) + " to the ratio.  The tolerance did not allow for the spread; it is not changed.")
R.data['summary'] = dict(own_rotation_worst=worst, per_hop_worst=hop, fixed_ratio=fr, double=dbl, rectified=rc, rectified_moving=rcm, double_moving=dbm,
                         lattice_slope=float(c[0]), explicit_over_coin_clock=ex, f0=f0,
                         single_ray=[dict(m=m, k_over_m=k, a_over_gf4=a, v0=v) for (m, k), (a, v) in ray.items()])
R.close()
