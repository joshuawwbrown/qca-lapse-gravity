"""Test 3: a clock reading with a true zero,  f = exp(-U) [1 - (U/U*)^p],  U = GM/(c^2 r).  G = c = M = 1.

Metric as sim_edge2 item C (ticks ~ f, hops ~ f^2):  ds^2 = -F dt^2 + (dr^2 + r^2 dOmega^2)/F,  F = f^2.
(a) beta from the series of f.   (b) shadow, ring frequency, damping, innermost orbit against (U*, p).
(c) l = 2 ringdown of the model's wave operator A (sim_edge2's evolve and matrix-pencil fit, imported unchanged).
(d) echo delays: a mirror at r* in the exponential metric (plan), the smooth family, and a time-domain run with a wall.
(e) 1D staggered-coin walk (rule A of sim_c2) running into a ramp of f down to stopped cells: what a stopped cell does.
Writes results/t3.txt, results/t3.json, results/t3_curves.npz.
"""
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar

import d14_thresholds as TH
import d14_inputs as IN

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RES = os.path.join(HERE, 'results')
sys.path.insert(0, os.path.join(BASE, 'sim_c2'))
import c2lib as L2  # noqa: E402

_spec = importlib.util.spec_from_file_location('edge2_strong', os.path.join(BASE, 'sim_edge2', 'itemC', 'strong.py'))
STRONG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(STRONG)               # defines evolve, pencil, qnm; its main() is not run

OUT, DATA = [], {}
GR = np.array([3*math.sqrt(3), 1/(3*math.sqrt(3)), 1/(3*math.sqrt(3)), 6**-1.5])   # shadow, ring frequency, damping, ISCO frequency
GSI, CSI, MSUN, LP, TP = 6.674e-11, 2.998e8, 1.989e30, 1.616e-35, 5.391e-44


def say(s=''):
    print(s, flush=True)
    OUT.append(s)


def reading(us, p):
    """u = ln f and its first two r-derivatives as numpy functions; us = None is the plain exponential"""
    r = sp.symbols('r', positive=True)
    u = -1/r + (sp.log(1 - (1/(r*us))**p) if us else 0)
    return tuple(sp.lambdify(r, e, 'numpy') for e in (u, sp.diff(u, r), sp.diff(u, r, 2)))


def geodesic(us, p):
    """as sim_edge2/itemC/strong.py geodesic(), for a general reading"""
    u, up, _ = reading(us, p)
    rs = 1/us if us else 0.0
    F = lambda r: np.exp(2*u(r))
    g = lambda r: 1 - 2*r*up(r)
    grid = np.linspace(max(rs*1.0001, 0.3), 8.0, 40001)
    sg = np.sign(g(grid))
    idx = np.nonzero(sg[:-1]*sg[1:] < 0)[0]
    rc = brentq(g, grid[idx[-1]], grid[idx[-1] + 1])            # outermost light ring
    bc = rc/F(rc)
    W = lambda r: F(r)**2*(1 - bc*bc*F(r)**2/r**2)
    h = 1e-4
    gam = math.sqrt(max((W(rc + h) - 2*W(rc) + W(rc - h))/h**2/2, 0.0))
    Fp = lambda r: 2*up(r)*F(r)
    R2 = lambda r: r*r/F(r)
    R2p = lambda r: (2*r - r*r*2*up(r))/F(r)
    Om2 = lambda r: Fp(r)/R2p(r)
    L2f = lambda r: R2(r)**2*Om2(r)/(F(r) - R2(r)*Om2(r))
    ri = minimize_scalar(L2f, bounds=(rc*1.2, 20), method='bounded', options=dict(xatol=1e-12)).x
    return np.array([bc, 1/bc, gam, math.sqrt(Om2(ri))])/GR - 1, rc, ri, len(idx)


def part_a():
    say("== 3a. weak field: f = 1 - U + a2 U^2 + ..., beta = 1/2 + a2 (gamma = 1 by the form of the metric) ==")
    U, Us = sp.symbols('U Us', positive=True)
    res, ok = {}, True
    for p in (2, 3, 4, 6):
        f = sp.exp(-U)*(1 - (U/Us)**p)
        s = sp.series(f, U, 0, 4).removeO()
        beta = sp.simplify(sp.Rational(1, 2) + s.coeff(U, 2))
        a3 = sp.simplify(s.coeff(U, 3) + sp.Rational(1, 6))
        res[p] = dict(a1=str(s.coeff(U, 1)), beta=str(beta), cubic_shift=str(a3))
        if p >= 3:
            ok &= sp.simplify(beta - 1) == 0
        say(f"   p = {p}: a1 = {s.coeff(U, 1)}, beta = {beta}, U^3 coefficient differs from the exponential's by {a3}")
    say(f"   p >= 3 keeps beta = 1 exactly (pre-registered): {'as registered' if ok else 'NOT as registered'}; p = 2 does not, p = 3 changes the U^3 term (the stored c3 of item C is -1/U*^3)")
    res['as_registered'] = bool(ok)
    return res


def part_b():
    say("\n== 3b. strong-field numbers against Schwarzschild; clock stops at r* = 1/U* (isotropic-type radius, GM/c^2) ==")
    eht = IN.V['EHT_VLTI']
    hi2 = eht[0] + 2*eht[2]
    g0, rc0, ri0, _ = geodesic(None, 3)
    say(f"   exponential reading (no zero): shadow {g0[0]*100:+.2f}%, ring frequency {g0[1]*100:+.2f}%, damping {g0[2]*100:+.2f}%, innermost-orbit frequency {g0[3]*100:+.2f}%; light ring r = {rc0:.4f}  (stored +4.63, -4.42, -4.42, -6.92)")
    say(f"   EHT Sgr A* shadow, VLTI prior: {eht[0]*100:+.0f}% +{eht[2]*100:.0f} -{eht[1]*100:.0f} (copied from sim_edge2), so the 2-sigma upper edge is {hi2*100:+.0f}%")
    say("    U*   r*     p | shadow   ring freq  damping   innermost orbit | light ring r | EHT (VLTI) sigma | inside 2 sigma")
    rows = {}
    for us in (1.0, 1.5, 2.0, 3.0, 4.0, 8.0):
        for p in (3, 4, 6):
            g, rc, ri, nring = geodesic(us, p)
            sig = (g[0] - eht[0])/eht[2]
            rows[f'{us},{p}'] = dict(shadow=g[0], ring_freq=g[1], damping=g[2], isco=g[3], light_ring=rc, isco_r=ri, eht_sigma=sig, light_rings=nring)
            say(f"   {us:4.1f}  {1/us:5.3f}  {p} | {g[0]*100:+7.2f}%  {g[1]*100:+7.2f}%  {g[2]*100:+7.2f}%  {g[3]*100:+7.2f}%        | {rc:7.4f}      | {sig:+5.1f}            | {'yes' if g[0] <= hi2 else 'NO'}")
    ok = all(abs(rows[f'{k[0]},{k[1]}']['shadow'] - v[0]) <= v[1] for k, v in TH.T3_SHADOW.items())
    ok1 = (rows['1.0,3']['shadow'] > hi2) == TH.T3_SHADOW_U1_EXCLUDED
    say(f"   pre-registered shadow +5.0 +- 0.4% at (U* = 4, p = 3) and +8.5 +- 1.5% at (2, 3): {'as registered' if ok else 'NOT as registered'};  (1, 3) outside the EHT 2-sigma edge: {'as registered' if ok1 else 'NOT as registered'}")
    us_lim = {}
    for p in (3, 4, 6):
        fn = lambda us: geodesic(us, p)[0][0] - hi2
        try:
            us_lim[p] = brentq(fn, 0.9, 8.0, xtol=1e-4)
        except ValueError:
            us_lim[p] = None
    say("   smallest U* the EHT 2-sigma edge allows: " + ', '.join(f"p = {p}: U* >= {v:.2f} (r* <= {1/v:.3f})" if v else f"p = {p}: all scanned U* allowed" for p, v in us_lim.items()))
    return dict(exp=dict(shadow=g0[0], ring_freq=g0[1], damping=g0[2], isco=g0[3]), rows=rows, us_min_eht=us_lim, as_registered=bool(ok and ok1))


def part_c():
    say("\n== 3c. l = 2 ringdown of the model's wave operator A, V = F^2 (6/r^2 - u'^2 - u''), time evolution + matrix pencil (sim_edge2 code) ==")
    ref = IN.V['MODEL_QNM_A']
    res = {}
    for us, p in ((None, 3), (4.0, 3), (2.0, 3), (2.0, 6)):
        u, up, upp = reading(us, p)
        rs = 1/us if us else 0.0
        Fm = lambda r: np.exp(2*u(np.maximum(r, rs*(1 + 1e-9) + 1e-12)))
        VA = lambda r: Fm(r)**2*(6/r**2 - up(np.maximum(r, rs*(1 + 1e-9) + 1e-12))**2 - upp(np.maximum(r, rs*(1 + 1e-9) + 1e-12)))
        w, spread, _sig, _prof = STRONG.qnm(Fm, VA, 2.0)
        d = (w - ref)/abs(ref)
        res[f'{us},{p}'] = dict(re=float(w.real), im=float(w.imag), spread=float(spread), rel_shift=float(abs(d)))
        say(f"   {'exponential' if us is None else f'U* = {us}, p = {p}':18s}: omega = {w.real:.5f} {w.imag:+.5f}i (+-{spread:.1e});  |shift| / |omega| from the stored 0.46422 - 0.09212i: {abs(d):.2e}"
            f"  (frequency {(w.real/ref.real - 1)*100:+.2f}%, damping {(w.imag/ref.imag - 1)*100:+.2f}%)")
    ok = res['4.0,3']['rel_shift'] <= TH.T3_QNM_SHIFT_MAX_U4 and res['None,3']['rel_shift'] <= 5e-3
    say(f"   pre-registered: U* = 4, p = 3 within 1% of the stored mode (and the exponential rerun reproduces it): {'as registered' if ok else 'NOT as registered'}")
    say("   the stored +24% against the measured gravitational mode (conflict C6) is therefore unchanged by a zero at U* >= 4.")
    res['as_registered'] = bool(ok)
    return res


def evolve_wall(speed, V, r_ref, x_left, x_right=200.0, delta=0.05, tmax=200.0, x0=10.0, width=3.0, xobs=20.0):
    """sim_edge2's diamond scheme for psi_tt = psi_xx - V psi, on x_left..x_right with psi = 0 at both ends (a mirror
    at x_left).  x is the tortoise coordinate, dr/dx = speed(r), r(0) = r_ref."""
    n = int(round((x_right - x_left)/(2*delta)))
    xe = x_left + 2*delta*np.arange(n + 1)
    xo = xe[:-1] + delta
    grid = np.sort(np.concatenate([xe, xo]))
    f = lambda x, r: speed(r)
    kw = dict(rtol=1e-11, atol=1e-13, method='DOP853', dense_output=True)
    sp_, sn_ = solve_ivp(f, [0, grid[-1]], [r_ref], **kw), solve_ivp(f, [0, grid[0]], [r_ref], **kw)
    rgrid = np.where(grid >= 0, sp_.sol(np.maximum(grid, 0))[0], sn_.sol(np.minimum(grid, 0))[0])
    Vg = V(rgrid)
    Ve, Vo = np.interp(xe, grid, Vg), np.interp(xo, grid, Vg)
    ce, co = 1 - delta*delta*Ve/2, 1 - delta*delta*Vo/2
    even = np.exp(-(xe - x0)**2/(2*width**2))
    even[0] = even[-1] = 0
    odd = 0.5*co*(even[:-1] + even[1:])
    iobs = int(np.argmin(np.abs(xe - xobs)))
    ts, ys = [0.0], [even[iobs]]
    for k in range(int(tmax/(2*delta))):
        new_e = even.copy()
        new_e[1:-1] = ce[1:-1]*(odd[:-1] + odd[1:]) - even[1:-1]
        new_e[0] = new_e[-1] = 0
        even = new_e
        odd = co*(even[:-1] + even[1:]) - odd
        ts.append(2*delta*(k + 1))
        ys.append(even[iobs])
    return np.array(ts), np.array(ys), float(rgrid[0])


def part_d():
    say("\n== 3d. echoes ==")
    res = {}
    gm_c3 = GSI*60*MSUN/CSI**3
    say("   (i) a mirror at r* = 1/U* in the unmodified exponential metric (stopped cells that reflect, abrupt stop): round trip from the light ring, 2 Int exp(2/r) dr")
    ok = True
    for us, exp in TH.T3_ECHO.items():
        d = 2*quad(lambda r: math.exp(2/r), 1/us, 2)[0]
        good = abs(d/exp - 1) <= TH.T3_ECHO_TOL
        ok &= good
        res[f'wall_{us}'] = d
        say(f"       U* = {us:.0f}: {d:7.2f} GM/c^3 (plan {exp}) = {d*gm_c3*1e3:6.2f} ms for 60 solar masses: {'as registered' if good else 'NOT as registered'}")
    # (ii) smooth family
    say("   (ii) the smooth family: hop rate f^2 ~ (r - r*)^2, so light needs a coordinate time ~ A/eps to come within eps of the zero")
    u, _, _ = reading(2.0, 3)
    eps = np.geomspace(1e-2, 1e-5, 7)
    tt = np.array([quad(lambda y: float(np.exp(-2*u(0.5 + math.exp(y)) + y)), math.log(e), math.log(1.5), limit=400)[0] for e in eps])   # y = ln(r - r*)
    slope = float(np.polyfit(np.log(eps[-4:]), np.log(tt[-4:]), 1)[0])
    A = float(tt[-1]*eps[-1])
    kap = math.exp(-2.0)*3/2.0*4.0                    # |df/dr| at r* for U* = 2, p = 3: exp(-U*) (p/U*) U*^2
    okd = abs(slope - TH.T3_SMOOTH_DIVERGENCE_EXPONENT[0]) <= TH.T3_SMOOTH_DIVERGENCE_EXPONENT[1]
    cell = LP/(GSI*60*MSUN/CSI**2)
    # lattice: f at the n-th cell from the zero is kappa n cell; sum of cell / f^2 = (pi^2/6) / (kappa^2 cell)
    t_lat = 2*(math.pi**2/6)/(kap**2*cell)*gm_c3
    okl = t_lat >= TH.T3_SMOOTH_DELAY_60MSUN_MIN_S
    say(f"       U* = 2, p = 3: one-way time to r* + eps grows as eps^{slope:+.3f} (pre-registered -1 +- 0.05): {'as registered' if okd else 'NOT as registered'};  A = {A:.3f} (1/kappa^2 = {1/kap**2:.3f}, kappa = |df/dr| at r*)")
    say(f"       with Planck cells and 60 solar masses the last cell is eps = {cell:.2e}: eikonal round trip {t_lat:.1e} s against the age of the universe 4.35e17 s "
        f"(pre-registered > 1e30 s): {'as registered' if okl else 'NOT as registered'}")
    res.update(smooth_exponent=slope, smooth_A=A, smooth_roundtrip_s=t_lat)
    # (iii) time-domain run with a mirror
    us = TH.T3_WALL_ECHO_U
    uu, up, upp = reading(None, 3)
    Fm = lambda r: np.exp(2*uu(r))
    VA = lambda r: Fm(r)**2*(6/r**2 - up(r)**2 - upp(r))
    xw = -quad(lambda r: math.exp(2/r), 1/us, 2)[0]
    t, y_wall, r_at_wall = evolve_wall(Fm, VA, 2.0, xw)
    _, y_free, _ = evolve_wall(Fm, VA, 2.0, -260.0)
    dlt = y_wall - y_free
    late = t > 20.0                                    # after the direct pulse has passed the observer
    t_prompt = float(t[late][np.argmax(np.abs(y_free[late]))])
    t_echo = float(t[np.argmax(np.abs(dlt))])
    amp = float(np.abs(dlt).max()/np.abs(y_free[late]).max())
    delay = t_echo - t_prompt
    oke = abs(delay/(2*abs(xw)) - 1) <= TH.T3_WALL_ECHO_TOL
    say(f"   (iii) time-domain run, operator A, mirror at r* = {1/us} (tortoise x = {xw:.2f}; grid reaches r = {r_at_wall:.4f}): largest echo arrives {delay:.1f} GM/c^3 after the largest prompt ringdown "
        f"(2 |x_wall| = {2*abs(xw):.1f}; pre-registered within 15%): {'as registered' if oke else 'NOT as registered'};  echo / prompt ringdown amplitude = {amp:.2f}")
    def first_peak(y, t_from, frac=0.1):
        a = np.abs(y)
        for i in range(1, len(a) - 1):
            if t[i] > t_from and a[i] > a[i - 1] and a[i] >= a[i + 1] and a[i] > frac*a[t > t_from].max():
                return float(t[i])
    d1 = first_peak(dlt, 20.0) - first_peak(y_free, 20.0)
    ph_in = abs(d1/(2*abs(xw)) - 1) <= TH.T3_WALL_ECHO_TOL
    say(f"       POST-HOC statistic (first peak of the echo minus first peak of the prompt ringdown): {d1:.1f} GM/c^3, {'inside' if ph_in else 'OUTSIDE'} the registered 15% band.  The registered statistic")
    say("       compared the LARGEST peaks; the echo train builds up for three cycles before it peaks (the space between mirror and light ring rings as a cavity), so it read 13 too long.")
    res.update(wall_run=dict(x_wall=xw, delay_registered_statistic=delay, delay_first_peaks_posthoc=d1, amplitude_ratio=amp, t_prompt=t_prompt, t_echo=t_echo,
                             registered_ok=bool(oke), posthoc_inside=bool(ph_in)))
    np.savez(os.path.join(RES, 't3_curves.npz'), t=t, y_wall=y_wall, y_free=y_free)
    say("   O3 echo searches [looked up, arXiv:2309.01894, Uchikata et al. 2023]: no significant echoes in the O3 binary-black-hole events (p-values consistent with noise);")
    say("       the abstract gives no amplitude limit, so this is a qualitative comparison: a perfect mirror with an echo this large, 8 to 80 ms after merger for 60 solar masses, is disfavoured, not excluded by a number here.")
    res['as_registered'] = bool(ok and okd and okl and oke)
    return res, kap


def ramp_run(k0, kappa, N=32768):
    """rule A, massless, 1D: f = 1 left of the ramp, falls linearly to 0 at x*, 0 beyond.  Returns returned share,
    measured round-trip time from the top of the ramp, eikonal prediction, norm error, deepest f reached by 1% of the packet."""
    x = np.arange(N)
    xs = 20000
    top = xs - int(round(1/kappa))
    f = np.clip(kappa*(xs - x), 0.0, 1.0)
    f[x > xs + 2000] = 1.0                                   # far side: plain vacuum, never reached
    th = L2.theta_field(x, f, 0.0, 1.0, 2)
    sigma = 15.0/k0
    start = top - 6*sigma - 200
    start -= start % 2
    R, Lw = L2.smooth_band_packet(N, float(start), sigma, k0, 0.0, 0.0, band=+1, trial=(1.0, 0.0))
    s = math.sin(k0)
    I = quad(lambda ph: 1/math.sqrt(ph**4 - s*s), math.sqrt(s), 1.0, limit=400)[0]
    tau = 2*math.cos(k0)/kappa*I
    steps = int(round((top - start) + tau + 6*sigma + 600))
    steps += steps % 2
    c, sn = np.cos(th), np.sin(th)
    deepest, done = 1.0, 0
    for chunk in range(0, steps, 200):
        n = min(200, steps - chunk)
        R, Lw = L2.step1d(R, Lw, c, sn, n)
        done += n
        d = np.abs(R)**2 + np.abs(Lw)**2
        cum = np.cumsum(d[::-1])[::-1]                       # share at or beyond each cell
        j = np.nonzero(cum >= 0.01)[0]
        if len(j):
            deepest = min(deepest, float(f[j[-1]]))
    d = np.abs(R)**2 + np.abs(Lw)**2
    n2 = float(d.sum())
    back = d[x < top - 100].sum()/n2
    xc = float((d*x)[x < top - 100].sum()/d[x < top - 100].sum())
    tau_meas = done - (top - start) - (top - xc)
    return dict(k0=k0, kappa=kappa, returned=float(back), tau=float(tau_meas), tau_eikonal=float(tau), norm_err=abs(n2 - 1), deepest_f=deepest, f_turn=math.sqrt(s), steps=done)


def part_e(kap_phys):
    say("\n== 3e. what a stopped cell does to a wave under the staggered coin (rule A, 1D, massless; dispersion sin(omega) = f^2 sin(k)) ==")
    x = np.arange(8192)
    f = np.ones(8192)
    f[3000] = 0.0
    th = L2.theta_field(x, f, 0.0, 1.0, 2)
    R, Lw = L2.smooth_band_packet(8192, 1500.0, 150.0, 0.15, 0.0, 0.0, band=+1, trial=(1.0, 0.0))
    R, Lw = L2.step1d(R, Lw, np.cos(th), np.sin(th), 3000)
    d = np.abs(R)**2 + np.abs(Lw)**2
    one = float(d[x < 3000].sum()/d.sum())
    say(f"   one cell with f = 0 in vacuum: share turned back {one:.9f} -> under rule A a stopped cell is a mirror; it cannot hold a packet")
    res = dict(single_stopped_cell_reflects=one, runs=[])
    ok = True
    for k0 in TH.T3_RAMP['k0s']:
        r = ramp_run(k0, TH.T3_RAMP['kappa'])
        good = r['returned'] >= TH.T3_RAMP_RETURNED_MIN and abs(r['tau']/r['tau_eikonal'] - 1) <= TH.T3_RAMP_DELAY_TOL and r['norm_err'] <= TH.T3_RAMP_NORM_TOL
        ok &= good
        res['runs'].append(r)
        say(f"   ramp f = (x* - x)/200, k0 = {k0}: returned {r['returned']:.6f}; round trip from the top of the ramp {r['tau']:.0f} ticks (eikonal with turning point at f^2 = sin k0: {r['tau_eikonal']:.0f}, "
            f"ratio {r['tau']/r['tau_eikonal']:.4f}); 1% of the packet got as deep as f = {r['deepest_f']:.3f} (turning point f = {r['f_turn']:.3f}); |norm^2 - 1| = {r['norm_err']:.1e}: {'as registered' if good else 'NOT as registered'}")
    say(f"   pre-registered (returned >= 0.99, delay within 3% of the eikonal, norm to 1e-9): {'as registered' if ok else 'NOT as registered'}")
    r1, r3 = res['runs'][0], res['runs'][-1]
    expo = math.log(r3['tau']/r1['tau'])/math.log(r3['k0']/r1['k0'])
    say(f"   delay against k0: exponent {expo:+.3f} (asymptotic law 1.311 x 2 / (kappa sqrt(k0)) gives -0.5): the wave turns back before the stopped cells, sooner for higher frequency")
    gm_c3 = GSI*60*MSUN/CSI**3
    w = 2*math.pi*250.0
    est = 2*1.311/(kap_phys*math.sqrt(w*TP))*gm_c3
    say(f"   ESTIMATE, not simulated (1D law carried to a 60 solar mass core, U* = 2, p = 3, Planck cells, 250 Hz wave): echo after {est:.1e} s = {est/3.156e7/1e9:.1f} Gyr;")
    say("       it scales as mass / sqrt(frequency).  An echo that late is outside every echo search.  The staggered coin needs a two-colouring, which a tetrahedral mesh lacks (test 5).")
    res.update(delay_exponent=expo, echo_estimate_s=est, as_registered=bool(ok))
    return res


def main():
    t0 = time.time()
    DATA['a'] = part_a()
    DATA['b'] = part_b()
    DATA['c'] = part_c()
    DATA['d'], kap = part_d()
    DATA['e'] = part_e(kap)
    DATA['runtime_s'] = time.time() - t0
    say(f"\n(runtime {DATA['runtime_s']:.0f} s)")
    json.dump(DATA, open(os.path.join(RES, 't3.json'), 'w'), indent=1, default=float)
    open(os.path.join(RES, 't3.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
