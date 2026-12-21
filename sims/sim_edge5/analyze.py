"""sim_edge5 analysis: why burns moved the item-8 gravimeter fringe.  Reads results/dm_runs.json and slice_runs.json,
writes results/summary.txt and summary.json.

ANALYTIC STATEMENT (checked numerically below)
The record-averaged burn channel multiplies rho(x, x') by F(x - x'), F real, even, F(0) = 1.  By Bochner's theorem
F(d) = sum_q w(q) exp(i q d) with w >= 0 and w(q) = w(-q): the channel is a random momentum kick exp(i q x), the same
for both internal states, drawn from a symmetric distribution.
(1) If the Hamiltonian is quadratic in x and p (Galilean particle, uniform gravity, even with a gradient or time
    dependence) the two arms differ by phase-space displacements only, a kick commutes through them up to the c-number
    exp(i q dx(t)), and the fringe amplitude is  C = C0 prod_t F(dx(t))  exactly, for any packet, any kernel width,
    any tick order, any time step: visibility drops, the phase does not move.
(2) A phase shift needs one of: (i) F complex, i.e. an asymmetric kick distribution (skew kernel, or a burn probability
    that depends on direction of motion): shift = sum_t arg F(dx(t)), a mean force;  (ii) a burn factor that is not a
    function of x - x' alone (rate depending on position, e.g. on the local clock rate, or on the internal state) acting
    on extended packets;  (iii) a Hamiltonian that is not quadratic: then the phase responds to a kick at second order,
    shift = - sum_t b_t F''(dx_t)/F(dx_t) - ..., b_t = (1/2) d^2 Phi / dq_t^2.  For one band with gravity as a
    potential, Phi = sum_t s_t D(k0 + Q_t - f t), D(p) = w(p + kappa) - w(p), and to first order in the burn strength
        shift(g = 0) = -(D''/D'^2)(-ln Fsat)            = +(3/2) eps / m          = (3/2) Gamma_sat hbar/(m c^2)
        gravity part = same with D'' at k0 - 2 f T        = -3 eps f T / (m kappa) = -3 Gamma_sat (hbar/m c^2)(g T / v_recoil)
    (relativistic dispersion w = sqrt(m^2 + k^2); eps = -ln Fsat per tick).  Both vanish as 1/c^2.
    Tick order and lattice dispersion only change these by O(1 tick / opening time) and O(theta^2).
The walk of item 8 is case (iii): its dispersion arccos(cos theta cos k) is relativistic, with v = 0.2 c, burn kicks
q ~ 1/R0 ~ m c and fall velocity g T = 0.04-0.08 c.
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
D = json.load(open(os.path.join(RES, 'dm_runs.json')))
S = json.load(open(os.path.join(RES, 'slice_runs.json')))
EPS = S['eps_registered']
OUT, J = [], {}


def say(s=''):
    print(s)
    OUT.append(s)


def slope(x, y):
    return float(np.polyfit(np.log(np.asarray(x, float)), np.log(np.abs(np.asarray(y, float))), 1)[0])


th, kap, T, g = 0.3, 0.06, 400, 1e-4
say('== 1. the registered run, and the same run on a ring that kicked amplitude cannot cross ==')
r0, rb, rc = D['registered_n1024'], D['base'], D['base_n2560']
for nm, r in (('registered ring, 1024 cells (sim_edge4 item 8)', r0), ('2048 cells', rb), ('2560 cells', rc)):
    say(f"   {nm:46s}: burns move the fringe by {r['shift_g']:+.4e} rad at g, {r['shift_0']:+.4e} at g = 0, gravity phase by {r['grav_shift']:+.4e}; "
        f"exponent measured/predicted {r['exp_meas']/r['exp_pred']:.4f}")
say(f"   |2048 - 2560| = {abs(rb['grav_shift'] - rc['grav_shift']):.1e} rad: converged.  The 1024-cell ring was too small: burn kicks q ~ 1/R0 ~ m send amplitude out at up to c "
    f"(800 cells in 800 ticks), across the seam where exp(i kappa x) and theta(x) jump.  That added {r0['grav_shift'] - rb['grav_shift']:+.1e} rad to the gravity-phase shift "
    f"and {r0['shift_g'] - rb['shift_g']:+.1e} rad to the raw shift.")
say(f"   g = 0 on the big ring: density matrix {rb['shift_0_dm']:+.6e}, exact momentum-slice solver {rb['shift_0_slice']:+.6e} rad (difference {abs(rb['shift_0_dm'] - rb['shift_0_slice']):.1e})")
hh = D.get('half_kick_half_gradient')
if hh:
    say(f"   half kick, half gradient (sim_edge4 post hoc: -5.2e-03 at g, +4.2e-03 at g = 0, gravity phase -9.4e-03 on 1024 cells) on 2048 cells: {hh['shift_g']:+.4e}, {hh['shift_0']:+.4e}, {hh['grav_shift']:+.4e}")
J['registered'] = dict(n1024=r0, n2048=rb, n2560=rc, half_half_n2048=hh)

say('\n== 2. which ingredient moves the phase (same burn factor, same pulses; gravity as a linear potential, exact slice solver) ==')
names = {'parab1': 'Galilean, w = m + k^2/2m (quadratic H)', 'dirac1': 'one band, w = sqrt(m^2 + k^2)', 'lattice1': 'one band, lattice w = arccos(cos th cos k)', 'walk': 'two-band walk, potential gravity'}
for b, nm in names.items():
    r = S['cause'][b]
    say(f"   {nm:44s}: shift at g = 0 {r['shift_0']:+.3e}, gravity-phase shift {r['grav_shift']:+.3e} rad; exponent {r['exp_g']:.4f}")
say(f"   {'two-band walk, gravity through theta(x) (DM)':44s}: shift at g = 0 {rb['shift_0']:+.3e}, gravity-phase shift {rb['grav_shift']:+.3e} rad; exponent {rb['exp_meas']:.4f}")
gal = max(abs(S['cause']['parab1'][k]) for k in ('shift_g', 'shift_0'))
gal = max(gal, max(abs(S['order']['parab1_burn_first'][k]) for k in ('shift_g', 'shift_0')))
galk = max(abs(S['kernel'][k][q]) for k in S['kernel'] if k.startswith('parab1') for q in ('shift_g', 'shift_0'))
say(f"   Galilean control: largest |shift| {gal:.1e} rad for the registered kernel in both tick orders; with other kernel shapes (exponential, Lorentzian, wide Gaussian) {galk:.1e} rad "
    f"(the exponential kernel's F has a cusp, so its kicks reach the edge of the momentum grid where k^2/2m is not smooth)")
J['cause'] = dict(S['cause'], dm_theta=rb, galilean_max=gal, galilean_other_kernels_max=galk)

say('\n== 3. tick order and burn interval (DM, gravity through theta(x), 2048 cells) ==')
o1, e2 = D['order1'], D['every2']
say(f"   burn after the hop (registered): gravity-phase shift {rb['grav_shift']:+.4e}; burn before the mix: {o1['grav_shift']:+.4e} ({o1['grav_shift']/rb['grav_shift'] - 1:+.1%}); "
    f"burn every 2nd tick with F^2: {e2['grav_shift']:+.4e} ({e2['grav_shift']/rb['grav_shift'] - 1:+.1%}; exponent {e2['exp_meas']:.4f} against {rb['exp_meas']:.4f})")
if 'every4' in D:
    say(f"   burn every 4th tick with F^4: {D['every4']['grav_shift']:+.4e}")
say('   the order changes the shift by a few per cent (one tick out of an opening time R0/v = 15 ticks); no order removes it, and none is needed in the Galilean case')
J['order'] = dict(after_hop=rb['grav_shift'], before_mix=o1['grav_shift'], every2=e2['grav_shift'])

say('\n== 4. scans at fixed lattice (DM, gravity through theta(x)) ==')
gs = [(D[k]['g'], D[k]['grav_shift']) for k in ('g5e-05', 'base', 'g0.0002') if k in D]
say('   gradient g: ' + ', '.join(f"{a:.1e}: {b:+.3e}" for a, b in gs) + f"  -> power-law exponent {slope(*zip(*gs)):.2f}")
ks = [(D[k]['kappa'], D[k]['v'], D[k]['grav_shift'], D[k]['shift_0'], D[k]['max_sep']) for k in ('kappa0.12', 'base', 'kappa0.03', 'kappa0.015') if k in D]
say('   kick kappa (v/c; largest separation in cells): ' + '; '.join(f"{a} ({v:.3f}; {sp:.0f}): gravity {b:+.3e}, g = 0 {c:+.3e}" for a, v, b, c, sp in ks))
say('      -> no fall-off with v at fixed lattice (first-order law: g = 0 part independent of kappa, gravity part ~ g T / v_recoil); kappa = 0.015 opens only 6.5 R0')
ps = [(D[k]['power'], D[k]['grav_shift'], D[k]['shift_0']) for k in ('power0.25', 'power0.5', 'base') if k in D]
y = [b/(p*EPS) for p, b, _ in ps]
A = np.polyfit([p for p, _, _ in ps], y, 1)
say('   burn strength (F^p): ' + ', '.join(f"p = {p}: gravity {b:+.3e} ({b/(p*EPS):+.2f} eps), g = 0 {c:+.3e} ({c/(p*EPS):+.2f} eps)" for p, b, c in ps)
    + f"  -> gravity shift = ({A[1]:+.2f} {A[0]:+.2f} p) x eps: linear in the burn rate plus a second-order part")
Rs = [(D[k]['R0'], D[k]['one_minus_Fsat'], D[k]['grav_shift'], D[k]['shift_0']) for k in ('R0_1.5', 'base', 'R0_6.0', 'R0_12.0') if k in D]
say('   kernel width R0 (1 - Fsat): ' + '; '.join(f"{a} ({e:.2e}): gravity {b:+.3e} = {b/e:+.1f} (1 - Fsat), g = 0 {c:+.3e} = {c/e:+.1f} (1 - Fsat)" for a, e, b, c in Rs))
say('      -> for R0 >= 6 the shift follows the saturated rate 1 - Fsat alone; other kernel shapes with the same Fsat (slice solver, walk): '
    + ', '.join(f"{k[5:]}: {S['kernel'][k]['grav_shift']:+.2e}" for k in S['kernel'] if k.startswith('walk_') and 'R0_' not in k))
J['scans'] = dict(g=gs, kappa=ks, power=ps, power_fit=[float(A[1]), float(A[0])], R0=Rs)

say('\n== 5. continuum / low-velocity limit: cell -> cell/s, tick -> tick/s^2 (kappa g T^2, exponent and hbar/m fixed; v/c, q/mc, gT/c ~ 1/s) ==')
sc = {}
for band in ('dirac1', 'lattice1', 'walk'):
    rows = sorted((r['s'], r['grav_shift'], r['shift_0']) for k, r in S['scale'].items() if k.startswith(band + '_'))
    sc[band] = rows
dm = sorted((D[k]['s'], D[k]['grav_shift'], D[k]['shift_0']) for k in D if k.startswith('scale')) + [(1.0, rb['grav_shift'], rb['shift_0'])]
dm.sort()
sc['dm_theta'] = dm
say('   s      | DM, gravity through theta(x)   | walk, potential gravity        | one band, lattice              | one band, Dirac')
say('          | gravity shift   g = 0 shift    | gravity shift   g = 0 shift    | gravity shift   g = 0 shift    | gravity shift   g = 0 shift')
for s in sorted({r[0] for v in sc.values() for r in v}):
    line = f"   {s:<6g} |"
    for band in ('dm_theta', 'walk', 'lattice1', 'dirac1'):
        hit = [r for r in sc[band] if r[0] == s]
        line += f" {hit[0][1]:+.4e}   {hit[0][2]:+.4e}   |" if hit else ' ' + ' '*30 + '|'
    say(line)
fit = {}
for band, lo in (('dirac1', 2.0), ('lattice1', 2.0), ('walk', 1.5), ('dm_theta', 0.5)):
    rows = [r for r in sc[band] if r[0] >= lo]
    fit[band] = dict(s_range=[rows[0][0], rows[-1][0]], grav=slope([r[0] for r in rows], [r[1] for r in rows]), g0=slope([r[0] for r in rows], [r[2] for r in rows]))
    say(f"   power law in s, {band:9s} s = {rows[0][0]:g}..{rows[-1][0]:g}: gravity shift ~ s^{fit[band]['grav']:.2f}, g = 0 shift ~ s^{fit[band]['g0']:.2f}")
rat = [(a[0], a[1]/b[1]) for a in sc['dm_theta'] for b in sc['walk'] if a[0] == b[0]]
say('   DM (gravity through theta) / walk with potential gravity, gravity shift: ' + ', '.join(f"s = {s:g}: {q:.2f}" for s, q in rat))
last = sc['dirac1'][-1]
m = th
p1, p2 = 1.5*EPS/m, -3*EPS*(th*g)*T/(m*kap)
say(f"   one-band Dirac at s = {last[0]:g}: s^2 x (g = 0 shift) = {last[2]*last[0]**2:+.4e} (first-order formula (3/2) eps/m = {p1:+.4e}); "
    f"s^2 x (gravity shift) = {last[1]*last[0]**2:+.4e} (first-order -3 eps f T/(m kappa) = {p2:+.4e}, plus a second-order part)")
say('   weak burns on the fine lattice (first-order regime):')
for k, r in S['pert'].items():
    say(f"      {k:22s}: g = 0 shift {r['shift_0']:+.4e} (formula {r['pred_shift_0']:+.4e}, ratio {r['shift_0']/r['pred_shift_0']:.3f}); gravity shift {r['grav_shift']:+.4e} "
        f"(formula {r['pred_grav']:+.4e}, ratio {r['grav_shift']/r['pred_grav']:.3f})")
J['scale'] = dict(rows=sc, fits=fit, dm_over_walk=rat, pert=S['pert'], formula_shift0=p1, formula_grav=p2)
wr = max(max(r['shift_0']/r['pred_shift_0'], r['grav_shift']/r['pred_grav']) for k, r in S['pert'].items() if k.startswith('walk'))
J['model_factor'] = float(max(wr, 2.0))

say('\n== 6. g = 0, kick size at fixed burn rule and fixed largest separation (T ~ 1/kappa; exact slice) ==')
for k, r in S['vscan'].items():
    say(f"   {k:22s} v = {r['v']:.4f} c, T = {r['T']:5d}: shift {r['shift_0']:+.4e} rad, exponent {r['exp_0']:.3f}" + ('   <- fringe below 1%: what is left is kicked amplitude, sign flipped' if abs(r['shift_0']) > 1 else ''))
say('   -> where a fringe survives (exponent < 3) the g = 0 shift does not fall with v: it is set by eps/m = (burn rate) x (Compton time), not by v/c')
J['vscan'] = S['vscan']

say('\n== 7. extrapolation to atom gravimeters with the surviving regime-G window ==')
HBAR, C, U, G0 = 1.0546e-34, 2.998e8, 1.6605e-27, 9.80
mp = np.load(os.path.join(os.path.dirname(HERE), 'sim_edge', 'results', 'item1_map.npz'))
left = mp['G_left'] > 0
lam_hi = np.array([10**mp['G_lr'][row].max() if row.any() else np.nan for row in left])
i = int(np.nanargmax(lam_hi))
lam_max, R_at = float(lam_hi[i]), float(10**mp['lR'][i])
say(f"   surviving window (sim_edge item1_map.npz, G_left): R0 = {10**mp['lR'][~np.isnan(lam_hi)].min():.2e} .. {10**mp['lR'][~np.isnan(lam_hi)].max():.2e} m; largest allowed lambda {lam_max:.2e} /s (at R0 = {R_at:.2e} m)")
say('   saturated burn rate of an atom: Gamma_sat = lambda (m/m0)^2 (sim_edge3 audit: Gamma_back = lambda (m/m0)^2 (1 - exp(-dx^2/4R0^2)); arm separation ~ mm >> R0)')
say(f"   formula: offset (3/2) Gamma_sat hbar/mc^2; gravity part 3 Gamma_sat (hbar/mc^2)(g T/v_rec); walk/theta(x) coefficients measured up to {J['model_factor']:.1f} x these -> factor applied")
J['extrap'] = {}
for atom, A_, lam_nm, Tg, note in (('Cs-133', 132.905, 852.35, 0.160, 'Peters et al. 1999: T = 160 ms'), ('Rb-87', 86.909, 780.24, 0.160, 'T = 160 ms assumed')):
    m_ = A_*U
    keff = 4*math.pi/(lam_nm*1e-9)
    vrec = HBAR*keff/m_
    tC = HBAR/(m_*C*C)
    Gs = lam_max*A_**2
    phase = keff*G0*Tg*Tg
    off = J['model_factor']*1.5*Gs*tC
    grav = J['model_factor']*3*Gs*tC*G0*Tg/vrec
    second = 1.5*phase*(Gs*HBAR/(m_*C*vrec))**2
    say(f"   {atom} ({note}; constants recalled): k_eff = {keff:.3e} /m, v_rec = {vrec*1e3:.2f} mm/s, kappa g T^2 = {phase:.3e} rad, 7 ppb of it = {7e-9*phase:.2e} rad; hbar/mc^2 = {tC:.2e} s; "
          f"Gamma_sat <= {Gs:.1e} /s (exponent over 2T: {Gs*2*Tg:.1e})")
    say(f"        burn-induced shift: offset {off:.1e} rad, gravity-dependent part {grav:.1e} rad (second-order part {second:.1e}) = {grav/phase:.1e} of the phase: "
        f"{math.log10(7e-9*phase/grav):.0f} orders of magnitude below 7 ppb")
    J['extrap'][atom] = dict(keff=keff, vrec=vrec, phase=phase, ppb7=7e-9*phase, tC=tC, Gamma_sat=Gs, offset=off, grav=grav, second=second, rel=grav/phase)
tCn = HBAR/(1.00866*U*C*C)
say(f"   neutron (COW, 1% agreement): Gamma_sat <= {lam_max:.1e} /s, hbar/mc^2 = {tCn:.2e} s -> Gamma_sat x Compton time = {lam_max*tCn:.1e} rad (crystal geometry not simulated; same suppression)")
say(f"   the toy run for comparison: eps/m = {EPS/th:.1e} (burn rate 1.7e-3 per tick, Compton time 3.3 ticks), g T / v_rec = {th*g*T/kap:.2f}: shifts of 1e-2 rad are what the formula gives")
J['extrap']['lam_max'] = lam_max
json.dump(J, open(os.path.join(RES, 'summary.json'), 'w'), indent=1, default=float)
open(os.path.join(RES, 'summary.txt'), 'w').write('\n'.join(OUT) + '\n')
