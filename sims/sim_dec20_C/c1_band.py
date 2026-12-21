"""C1-B: band of the tick with both gadgets.  Identities that carry the 1D regressions over, the free-fall shift against theta and
direction, the limiting speed at k >> theta, dispersion of light, and the eta(Ti, Pt) arithmetic against tick length.  No dynamics."""
import math
import numpy as np
import c_lib as L
import c_thresholds as TH
from c_common import Report

R = Report('c1_band')
say = R.say
RHO = TH.RHO

say('== B1 identities ==')
ks = np.linspace(-math.pi, math.pi, 401)
d1 = d2 = d3 = 0.0
for th in (0.0, 0.003125, 0.05, 0.1):
    d1 = max(d1, float(np.abs(L.energy(ks, 0.0, th, RHO, RHO) - L.energy(ks, 0.0, th, RHO, 0.0)).max()))
    d2 = max(d2, float(np.abs(L.energy(ks, 0.0, th, RHO, RHO) - L.energy(0.0, ks, th, RHO, RHO)).max()))
    d3 = max(d3, abs(float(L.energy(0.0, 0.0, th, RHO, RHO)) - 4*th))
say(f"   on k_y = 0 the tick with both gadgets equals the x-gadget tick: largest |E difference| {d1:.1e} (<= {TH.B_ID_TOL}): {R.check('B1 k_y = 0 line = x-gadget tick', d1 <= TH.B_ID_TOL, 'mine')}")
say(f"   E(k, 0) = E(0, k): {d2:.1e}: {R.check('B1 x <-> y', d2 <= TH.B_ID_TOL, 'mine')};   E(0) = 4 th: {d3:.1e}: {R.check('B1 rest energy', d3 <= TH.B_ID_TOL, 'mine')}")
say("   consequence: W7a-d of sim_wilson/results/reg1d.txt (free fall, composite, gravimeter, no signalling along one axis) hold unchanged with both gadgets, along x and along y.")
R.data['identities'] = dict(ky0=d1, xy=d2, rest=d3)

say('\n== B2 free-fall factor F = a / (g c^2) of a walker at rest, c = 2: shift against theta and direction ==')
say('   th          F(rho 0)     F(both)      [F(both) - F(0)] / th    c_eff/2 - 1 (both)   largest |F(phi)/F(0) - 1| over 8 directions (both)')
rows, ok_shift, ok_iso = [], True, True
phis = [i*math.pi/8 for i in range(8)]
for th in TH.B_THETAS:
    f0, fb = L.fall_factor(th, 0.0, 0.0), L.fall_factor(th, RHO, RHO)
    iso = max(abs(L.fall_factor(th, RHO, RHO, p)/fb - 1) for p in phis)
    iso0 = max(abs(L.fall_factor(th, 0.0, 0.0, p)/f0 - 1) for p in phis)
    sh = (fb - f0)/th
    ce = math.sqrt(L.ceff2(th, RHO, RHO))/2 - 1
    rows.append(dict(th=th, F0=f0, Fb=fb, shift=sh, ceff=ce, iso=iso, iso0=iso0))
    ok_shift &= abs(sh - TH.B_SHIFT[0]) <= TH.B_SHIFT[1]
    ok_iso &= iso <= TH.B_ISO
    say(f"   {th:<10g}  {f0:.8f}   {fb:.8f}   {sh:+.4f}                  {ce:+.3e}           {iso:.1e}   (rho 0: {iso0:.1e})")
R.data['fall'] = rows
say(f"   shift / th = {TH.B_SHIFT[0]} +- {TH.B_SHIFT[1]} at every th: {R.check('B2 free-fall shift 0.564 th', ok_shift)};   same in 8 directions to {TH.B_ISO}: {R.check('B2 shift isotropic', ok_iso, 'mine')}")
small = [r for r in rows if r['th'] <= 0.0125]
say(f"   small-th limit of the shift: {small[-1]['shift']:+.5f} th;  F(both) - 1 = {small[-1]['Fb'] - 1:+.3e} at th = {small[-1]['th']:g} (F(0) - 1 = {small[-1]['F0'] - 1:+.1e}: the ungapped walk has only a th^2 term)")
say("   reading: a = g c_eff^2(th), c_eff^2 = E0 E''(0): the 'free-fall shift' is the walker's own limiting speed, which grows with its coin angle.")

say('\n== B3 is the speed shift a small-k effect?  D = [E^2(k, th) - E^2(k, 0) - (4 th)^2] / (4 k^2 th) with both gadgets ==')
th = 0.003125
Dv = {}
for k in (0.01, 0.03, 0.1, 0.3):
    D = float(L.energy(k, 0.0, th, RHO, RHO)**2 - L.energy(k, 0.0, 0.0, RHO, RHO)**2 - (4*th)**2)/(4*k*k*th)
    Dd = float(L.energy(k/math.sqrt(2), k/math.sqrt(2), th, RHO, RHO)**2 - L.energy(k/math.sqrt(2), k/math.sqrt(2), 0.0, RHO, RHO)**2 - (4*th)**2)/(4*k*k*th)
    D0 = float(L.energy(k, 0.0, th, 0.0, 0.0)**2 - L.energy(k, 0.0, 0.0, 0.0, 0.0)**2 - (4*th)**2)/(4*k*k*th)
    Dv[k] = (D, Dd, D0)
    say(f"   th {th}, k = {k:<5g} ({k/th:5.0f} th): D = {D:+.4f} along x, {Dd:+.4f} along the diagonal   (no gadgets: {D0:+.1e})")
okD = all(abs(Dv[k][0]/TH.B_LIMIT[0] - 1) <= TH.B_LIMIT[1] for k in (0.03, 0.1))
say(f"   D = {TH.B_LIMIT[0]} within {TH.B_LIMIT[1]:.0%} at k = 0.03 and 0.1: {R.check('B3 speed shift persists at k >> th', okD, 'mine')}")
R.data['limit'] = {str(k): v for k, v in Dv.items()}
# Wilson form: E^2 = (4 th + a k^2)^2 + 4 k^2  ->  a from the th-linear term, a from light
a_th = small[-1]['shift']/2
h = 1e-4
vg = lambda k, rx, ry, phi=0.0: float(L.energy((k + h)*math.cos(phi), (k + h)*math.sin(phi), 0.0, rx, ry) - L.energy((k - h)*math.cos(phi), (k - h)*math.sin(phi), 0.0, rx, ry))/(2*h)
say('\n== B4 light (th = 0): group speed / 2 - 1 = alpha k^2 ==')
al = {}
for k in (0.02, 0.05, 0.1):
    al[k] = dict(x_both=(vg(k, RHO, RHO)/2 - 1)/k**2, x_none=(vg(k, 0.0, 0.0)/2 - 1)/k**2,
                 d_both=(vg(k, RHO, RHO, math.pi/4)/2 - 1)/k**2, d_none=(vg(k, 0.0, 0.0, math.pi/4)/2 - 1)/k**2)
    say(f"   k = {k:<5g}: alpha along x: both gadgets {al[k]['x_both']:+.5f}, none {al[k]['x_none']:+.1e};   along the diagonal: both {al[k]['d_both']:+.5f}, none {al[k]['d_none']:+.5f}")
ax = al[0.02]['x_both']
say(f"   alpha on axis with both gadgets in ({TH.B_LIGHT_ALPHA[0]}, {TH.B_LIGHT_ALPHA[1]}) (3 a^2 / 8 with a = {a_th:.3f} from the shift: {3*a_th**2/8:.4f}): {R.check('B4 light dispersion on axis', TH.B_LIGHT_ALPHA[0] <= ax <= TH.B_LIGHT_ALPHA[1], 'mine')}")
say(f"   without gadgets light is exactly non-dispersive on axis and has alpha = {al[0.02]['d_none']:+.4f} on the diagonal (the walk's own k^2 anisotropy); with both gadgets {al[0.02]['d_both']:+.4f}.")
R.data['light'] = {str(k): v for k, v in al.items()}

say('\n== B5 arithmetic against tick length (not measurements; constants CODATA from memory as in sim_dec20_critique/arith.py) ==')
hbar, c, G, mp = 1.054571817e-34, 2.99792458e8, 6.67430e-11, 1.67262192e-27
tP = math.sqrt(hbar*G/c**5)
th_p = mp*c*c/hbar*tP
sc = (8.0e-28/c)/tP
s0 = small[-1]['shift']
etas = {}
for lab, scale in (('Planck tick', 1.0), ('tick at the cell bound 8e-28 m', sc)):
    thN = th_p/4*scale
    eta = s0*thN*8.6e-4
    etas[lab] = eta
    say(f"   {lab}: nucleon coin angle th_N = {thN:.2e}; free-fall shift {s0:.3f} th_N = {s0*thN:.2e}; x 8.6e-4 (critique's composition estimate) -> eta(Ti, Pt) ~ {eta:.1e}  "
        f"(MICROSCOPE {TH.MICROSCOPE}: margin {TH.MICROSCOPE/eta:.1e});   limiting speed above light: c_eff/c - 1 = {s0/2*thN:.1e}")
ok = abs(etas['Planck tick']/TH.B_ETA_PLANCK - 1) <= TH.B_ETA_TOL and abs(etas['tick at the cell bound 8e-28 m']/TH.B_ETA_CELL - 1) <= TH.B_ETA_TOL
say(f"   plan V2 estimates {TH.B_ETA_PLANCK:g} and {TH.B_ETA_CELL:g} reproduced within {TH.B_ETA_TOL:.0%}: {R.check('B5 eta arithmetic', ok)}")
say(f"   eta grows in proportion to the tick: it reaches MICROSCOPE's 2.7e-15 at a tick of {TH.MICROSCOPE/etas['Planck tick']:.1e} Planck times (cell {TH.MICROSCOPE/etas['Planck tick']*1.616e-35:.1e} m).")
say("   NOT REGISTERED (noticed while writing the pre-registration, arithmetic only): the same term makes a nucleon's limiting speed exceed the speed of light by")
say(f"   {s0/2:.3f} th_N = {s0/2*th_p/4:.1e} (Planck tick) to {s0/2*th_p/4*sc:.1e} (cell bound).  A proton faster than light radiates in vacuum above E = m / sqrt(2 delta):")
for lab, scale in (('Planck tick', 1.0), ('cell bound', sc)):
    dl = s0/2*th_p/4*scale
    say(f"      {lab}: delta = {dl:.1e} -> threshold {0.938272e9/math.sqrt(2*dl):.1e} eV;  protons of 1e20 eV require delta < {0.5*(0.938272e9/1e20)**2:.1e}")
say("   (if the composite follows its constituents, C1-P, the angle that counts is the constituents' and the number changes by their mass ratio.)")
R.data['eta'] = etas
R.data['shift_small_th'] = s0
R.close()
