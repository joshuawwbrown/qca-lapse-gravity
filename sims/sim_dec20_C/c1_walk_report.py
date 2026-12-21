"""Collects results/walk_runs/*.json (c1_walk.py) and applies the registered comparisons -> results/c1_walk.txt, .json"""
import json, math, os
import numpy as np
import c_thresholds as TH
from c_common import Report, RES

R = Report('c1_walk')
say = R.say
ld = lambda n: json.load(open(os.path.join(RES, 'walk_runs', n + '.json')))
c = ld('code')
say(f"== W1 kernel walk2d.c against the Bloch tick: {c['bloch']:.1e}; norm after 200 ticks with random coin angles: {c['norm']:.1e} (<= {TH.W_CODE}): {R.check('W1 kernel', max(c['bloch'], c['norm']) <= TH.W_CODE, 'mine')} ==")
C = TH.W_FALL
say(f"\n== W2 free fall of a packet at rest (torus {C['N']}^2, sigma {C['sig']:g}, g {C['g']:g}, {C['T']} ticks; a = 2 x quadratic coefficient of the centroid along the field) ==")
say('   th     direction   gadgets   a_wave/(g c^2)   band rays (bundle)   wave/rays - 1   band factor at k = 0   |norm - 1|')
rows, worst = {}, 0.0
for th in C['thetas']:
    for d in C['dirs']:
        for rho in ('none', 'both'):
            r = ld(f'fall_th{th}_d{d[0]}{d[1]}_{rho}')
            rows[(th, tuple(d), rho)] = r
            worst = max(worst, abs(r['a_wave']/r['a_ray'] - 1))
            say(f"   {th:<5g}  ({d[0]}, {d[1]})      {rho:<5}     {r['F_wave']:.6f}         {r['F_ray']:.6f}             {r['a_wave']/r['a_ray'] - 1:+.2e}       {r['F_band']:.6f}               {r['nerr']:.0e}")
say(f"   wave against its own band rays: largest |ratio - 1| = {worst:.1e} (<= {TH.W_FALL_EIK}): {R.check('W2 fall = band rays', worst <= TH.W_FALL_EIK, 'mine')}")
ok_s, ok_i, lines = True, True, []
for th in C['thetas']:
    Fb = [rows[(th, tuple(d), 'both')]['F_wave'] for d in C['dirs']]
    spread = max(Fb)/min(Fb) - 1
    ok_i &= spread <= TH.W_FALL_ISO
    for d in C['dirs']:
        sw = rows[(th, tuple(d), 'both')]['a_wave']/rows[(th, tuple(d), 'none')]['a_wave'] - 1
        sr = rows[(th, tuple(d), 'both')]['a_ray']/rows[(th, tuple(d), 'none')]['a_ray'] - 1
        ok_s &= abs(sw/sr - 1) <= TH.W_FALL_SHIFT
        lines.append(f"th {th:g} ({d[0]}, {d[1]}): wave {sw:+.5f} = {sw/th:+.3f} th, rays {sr:+.5f}")
    say(f"   th {th:g}: spread of a_wave over the 4 directions with both gadgets {spread:.1e}")
say("   shift a(both)/a(none) - 1:  " + ';  '.join(lines))
say(f"   wave shift = ray shift within {TH.W_FALL_SHIFT:.0%}: {R.check('W2 shift as the band predicts', ok_s)};   isotropic to {TH.W_FALL_ISO}: {R.check('W2 fall isotropic', ok_i, 'mine')}")
say("   (the packets have a momentum spread, so the shift per th of a packet is below the k = 0 value 0.565)")
R.data['fall'] = {f'{k[0]}_{k[1][0]}{k[1][1]}_{k[2]}': v for k, v in rows.items()}

C = TH.W_GRAV
say(f"\n== W3 gravimeter: two packets at rest {C['sep']} cells apart along the field (torus {C['N']}^2, sigma {C['sig']:g}, th {C['th']}, g {C['g']:g}, {C['T']} ticks) ==")
g = {}
for d in C['dirs']:
    for rho in ('none', 'both'):
        r = ld(f'grav_d{d[0]}{d[1]}_{rho}')
        g[(tuple(d), rho)] = r
        say(f"   ({d[0]}, {d[1]}) {rho:<5}: relative phase {r['dphi']:+.7f} rad; first-order band theory {r['pred']:+.7f} (ratio - 1 = {r['dphi']/r['pred'] - 1:+.1e}); "
            f"-E0 (f1 - f2) T = {r['naive']:+.7f} (ratio {r['dphi']/r['naive']:.5f}); overlaps {r['packets']['1']['vis']:.5f}, {r['packets']['2']['vis']:.5f}; norm {max(r['packets'][k]['nerr'] for k in '12'):.0e}")
w = max(abs(r['dphi']/r['pred'] - 1) for r in g.values())
say(f"   against band theory: largest |ratio - 1| = {w:.1e} (<= {TH.W_GRAV_EIK}): {R.check('W3 gravimeter = band theory', w <= TH.W_GRAV_EIK)}")
oks, okn, txt = True, True, []
for d in C['dirs']:
    a, b = g[(tuple(d), 'both')], g[(tuple(d), 'none')]
    sh, shp = a['dphi']/b['dphi'] - 1, a['pred']/b['pred'] - 1
    oks &= abs(sh - shp) <= TH.W_GRAV_SHIFT
    na, nb = a['dphi']/a['naive'], b['dphi']/b['naive']
    okn &= TH.W_GRAV_NAIVE[0] <= na <= TH.W_GRAV_NAIVE[1] and TH.W_GRAV_NAIVE[0] <= nb <= TH.W_GRAV_NAIVE[1] and abs(na - nb) <= 1e-3
    txt.append(f"({d[0]}, {d[1]}): phase(both)/phase(none) - 1 = {sh:+.2e} (band {shp:+.2e}); phase / naive = {nb:.5f} (none), {na:.5f} (both)")
say("   " + ';  '.join(txt))
say(f"   gadget shift of the phase as the band predicts (to {TH.W_GRAV_SHIFT}): {R.check('W3 gravimeter shift', oks, 'mine')};   deficit against -E0 (f1 - f2) T in {TH.W_GRAV_NAIVE} and equal for both: {R.check('W3 deficit is the momentum spread', okn)}")
R.data['grav'] = {f'{k[0][0]}{k[0][1]}_{k[1]}': v for k, v in g.items()}

C = TH.W_MESH1D
say(f"\n== W4 1D graded mesh (cells per coordinate length exp(2U), coin angle th exp(-U)), U = {C['U0']} / (1 + ((x - 2000)/{C['w']:g})^2) ==")
m = {rho: ld('mesh1d_' + rho) for rho in ('none', 'both')}
for rho in ('none', 'both'):
    l = m[rho]['light']
    say(f"   {rho:<5} light: moved {l['advance']:.4f} cells in {l['T']} ticks (speed/2 - 1 = {l['speed_err']:+.1e}); cells between x = 1500 and 2500: {l['cells']:.4f}; delay / integral of U = {l['shapiro']:.4f}; turned back {l['back']:.1e}")
say(f"   light speed 2 cells per tick to {TH.W_LIGHT_SPEED}: {R.check('W4 light speed', all(abs(m[r]['light']['speed_err']) <= TH.W_LIGHT_SPEED for r in m), 'mine')};   "
    f"Shapiro {TH.W_SHAPIRO[0]} within {TH.W_SHAPIRO[1]:.0%}: {R.check('W4 Shapiro', all(abs(m[r]['light']['shapiro']/TH.W_SHAPIRO[0] - 1) <= TH.W_SHAPIRO[1] for r in m))}")
for rho in ('none', 'both'):
    a = m[rho]['massive']
    say(f"   {rho:<5} massive (th {C['th']}, k {C['k']}, sigma {C['sig']:g}, {C['T']} ticks): lag behind the flat mesh {a['lag_wave']:+.4f} coordinate cells; band rays {a['lag_ray']:+.4f}; ratio {a['lag_wave']/a['lag_ray']:.4f}")
say(f"   lag = rays within {TH.W_LAG:.0%}: {R.check('W4 massive lag = band rays', all(abs(m[r]['massive']['lag_wave']/m[r]['massive']['lag_ray'] - 1) <= TH.W_LAG for r in m))}")
say("   POST-HOC: the registered packet has wavelength 251 cells against a bump 30 wide; ~1e-4 of it is reflected and sits ~1400 cells behind, which drags the centroid.")
for var, lab in (('', 'registered packet'), ('_posthoc', "m1's ratio of wavelength to bump (th 0.05, k 0.05)")):
    for rho in ('none', 'both'):
        a = ld('mesh1d' + var + '_' + rho)['massive']
        say(f"      {lab}, {rho:<5}: reflected {a['reflected']:.1e}; lag of what passed the bump {a['lag_wave_fwd']:+.4f}, rays {a['lag_ray']:+.4f}, ratio {a['lag_wave_fwd']/a['lag_ray']:.4f}; all of it {a['lag_wave']/a['lag_ray']:.4f}")
    a, b = ld('mesh1d' + var + '_both')['massive'], ld('mesh1d' + var + '_none')['massive']
    say(f"      gadget shift of the lag: wave (passed part) {a['lag_wave_fwd']/b['lag_wave_fwd'] - 1:+.4f}, rays {a['lag_ray']/b['lag_ray'] - 1:+.4f}")
R.data['mesh1d'] = m
R.close()
