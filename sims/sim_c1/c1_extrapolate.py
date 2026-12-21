"""From the box results to the universe: energy against critical, detector-band spectra, and what each repair needs.

Uses the box only through results/verdicts.json (measured rate / estimate for each source); everything else here is
arithmetic in SI units on the regime-G window of sim_edge/results/item1_map.npz.  Nothing is redshifted: the rate is
taken constant for 13.8 Gyr, as in the reviewer's estimate (changes factors of order one).

    S(R0, lambda)   = m0^2 / (4 (4 pi)^1.5 R0^3 lambda)                 record noise, two-sided  [kg^2 s / m^3]
    du/dt           = 2 pi G c^2 S n_k x (box factor),  n_k = 1/(8 pi^1.5 R0^3)
    Omega(f)        = (1/u_crit) du/dln f x t_age = t_age 2 pi G c^2 S (k^3 / 2 pi^2) exp(-k^2 R0^2) X(k) / u_crit,  k = 2 pi f/c
    X(k) = 1 (source i);  4 (k l)^4 tensor part of white M_ij with S_M = S l^4 (source ii);  0 tensor (source iii);
           |H(c k tau)|^2 for a time-averaged record (source iv).
Run: python3 c1_extrapolate.py -> results/extrapolate.txt, results/extrapolate.json
"""
import json
import math
import os

import numpy as np
from scipy import integrate

import c1_thresholds as TH
from c1_inputs import INPUTS, V

HERE = os.path.dirname(os.path.abspath(__file__))
G, C, M0, HBAR = 6.674e-11, 2.998e8, 1.6605e-27, 1.0546e-34
MPC = 3.0857e22
H0 = V['H0'] * 1e3 / MPC
RHO_CRIT = 3 * H0 ** 2 / (8 * math.pi * G)
U_CRIT = RHO_CRIT * C ** 2
T_AGE = V['T_AGE']
YEAR = 3.156e7


def s_rho(r0, lam):
    return M0 ** 2 / (4 * (4 * math.pi) ** 1.5 * r0 ** 3 * lam)


def nk(r0):
    return 1.0 / (8 * math.pi ** 1.5 * r0 ** 3)


def u_over_crit(r0, lam, factor=1.0):
    return factor * 2 * math.pi * G * C ** 2 * s_rho(r0, lam) * nk(r0) * T_AGE / U_CRIT


def omega(f, r0, lam, x=1.0):
    k = 2 * math.pi * f / C
    return T_AGE * 2 * math.pi * G * C ** 2 * s_rho(r0, lam) * k ** 3 / (2 * math.pi ** 2) * math.exp(-(k * r0) ** 2) * x / U_CRIT


# ---- time-averaging kernels |H(w tau)|^2 and the n_k they leave (c tau >> R0)
def nk_tau(kernel, r0, tau):
    ct = C * tau
    if kernel == 'gaussian':          # |H|^2 = exp(-w^2 tau^2)
        return 1.0 / (8 * math.pi ** 1.5 * (r0 ** 2 + ct ** 2) ** 1.5)
    if kernel == 'sharp':             # reviewer's cut: only k < 1/(c tau)
        return min(nk(r0), 1.0 / (6 * math.pi ** 2 * ct ** 3))
    if kernel == 'boxcar':            # running mean over tau; |H|^2 = sinc^2(w tau/2); measured in the box (source iv)
        f = lambda k: k * k * math.exp(-(k * r0) ** 2) * (math.sin(0.5 * k * ct) / (0.5 * k * ct)) ** 2 if k > 0 else 0.0
        if ct > 30 * r0:
            return 1.0 / (2 * math.pi ** 1.5 * r0 * ct ** 2)
        val = integrate.quad(f, 0, 8 / r0, limit=2000)[0]
        return val / (2 * math.pi ** 2)
    if kernel == 'exponential':       # leaky sum, |H|^2 = 1/(1 + w^2 tau^2)
        if ct > 30 * r0:
            return 1.0 / (4 * math.pi ** 1.5 * r0 * ct ** 2)
        f = lambda k: k * k * math.exp(-(k * r0) ** 2) / (1 + (k * ct) ** 2)
        return integrate.quad(f, 0, 8 / r0, limit=2000)[0] / (2 * math.pi ** 2)
    raise ValueError(kernel)


def h2(kernel, x):
    """|H|^2 at w tau = x (boxcar: envelope of sinc^2)."""
    if kernel == 'gaussian':
        return math.exp(-x * x)
    if kernel == 'sharp':
        return 1.0 if x < 1 else 0.0
    if kernel == 'boxcar':
        return min(1.0, 4 / (x * x))
    return 1 / (1 + x * x)


def tau_needed_total(kernel, r0, lam, target):
    """Smallest tau with u(13.8 Gyr)/critical <= target."""
    need = target / u_over_crit(r0, lam)
    if need >= 1:
        return 0.0
    lo, hi = 1e-20, 1e12
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if nk_tau(kernel, r0, mid) / nk(r0) > need:
            lo = mid
        else:
            hi = mid
    return hi


def tau_needed_band(kernel, r0, lam, f, bound):
    need = bound / omega(f, r0, lam)
    if need >= 1:
        return 0.0
    if kernel == 'sharp':
        return 1 / (2 * math.pi * f)
    lo, hi = 1e-12, 1e12
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if h2(kernel, 2 * math.pi * f * mid) > need:
            lo = mid
        else:
            hi = mid
    return hi


# ---- cost of the breathing record: integrals over k (point masses; l = breathing length)
def w_sphere(x):
    return np.where(x > 1e-3, 3 * (np.sin(x) - x * np.cos(x)) / np.maximum(x, 1e-3) ** 3, 1 - x * x / 10)


def lpf_factor(r0, ell, radius):
    """Force noise on a uniform sphere: breathing record (noise spectrum S (k l)^4) / white record, same S.
    Window function exact for k R < 50, cycle-averaged (9/2)(1 + 1/x^2)/x^4 above."""
    k1 = np.linspace(1e-6 / radius, 50 / radius, 400001)
    k2 = np.logspace(math.log10(50 / radius), math.log10(max(12 / r0, 100 / radius)), 200001)
    wavg = 4.5 * (1 + 1 / (k2 * radius) ** 2) / (k2 * radius) ** 4
    num = (np.trapezoid((k1 * ell) ** 4 * np.exp(-(k1 * r0) ** 2) * w_sphere(k1 * radius) ** 2, k1)
           + np.trapezoid((k2 * ell) ** 4 * np.exp(-(k2 * r0) ** 2) * wavg, k2))
    den = (np.trapezoid(np.exp(-(k1 * r0) ** 2) * w_sphere(k1 * radius) ** 2, k1)
           + np.trapezoid(np.exp(-(k2 * r0) ** 2) * wavg, k2))
    return float(num / den)


def one_minus_sinc(x):
    return np.where(x > 1e-3, 1 - np.sin(x) / np.maximum(x, 1e-3), x * x / 6)


def backaction_factor(dx, r0, ell):
    """Decoherence rate of a point mass in two places dx apart: breathing record / old record (same S)."""
    k = np.logspace(math.log10(1e-6 / max(dx, r0)), math.log10(12 / r0), 400001)
    blur = np.exp(-(k * r0) ** 2)
    num = np.trapezoid(k ** 2 * one_minus_sinc(k * dx) * blur / (k * ell) ** 4, k)
    den = np.trapezoid(k ** 2 * one_minus_sinc(k * dx) * blur, k)
    return float(num / den)


def noise_dephasing_factor(dx, r0, ell):
    """Dephasing by the record's potential noise, point mass, two places dx apart: breathing / old (same S)."""
    k = np.logspace(math.log10(1e-6 / max(dx, r0)), math.log10(12 / r0), 400001)
    blur = np.exp(-(k * r0) ** 2)
    num = np.trapezoid(k ** 2 * one_minus_sinc(k * dx) * blur * (k * ell) ** 4 / k ** 4, k)
    den = np.trapezoid(k ** 2 * one_minus_sinc(k * dx) * blur / k ** 4, k)
    return float(num / den)


def main():
    lines, out = [], {}

    def say(s=''):
        lines.append(s)
        print(s)

    ver = json.load(open(os.path.join(HERE, 'results', 'verdicts.json')))
    box_i = float(ver['t00_rate']['text'].split()[0])
    say('== inputs ==')
    for n, v, w, st, src in INPUTS:
        say(f'   {n:<18} {v:<10g} [{st}] {w} {src}')
    say(f'   critical density {RHO_CRIT:.3e} kg/m^3 = {U_CRIT:.3e} J/m^3 (from H0);  box factor for source (i): {box_i:.4f}')
    f25, fyr = 25.0, 1.0 / YEAR
    om_ng = 2 * math.pi ** 2 * fyr ** 2 * V['NG15_A'] ** 2 / (3 * H0 ** 2)
    say(f'   NANOGrav: Omega_gw(1/yr) = 2 pi^2 f^2 h_c^2 / (3 H0^2) = {om_ng:.2e}')
    out['omega_nanograv'] = om_ng

    # ---- 1. critic's and reviewer's numbers
    say('\n== 1. the numbers to verify ==')
    c = TH.CRITIC
    u1 = u_over_crit(c['R0'], c['lam'], box_i)
    o1 = omega(f25, c['R0'], c['lam'], box_i)
    say(f"   R0 = {c['R0']:g} m, lambda = {c['lam']:g} /s: u/critical after 13.8 Gyr = {u1:.2e} (critic {c['u_over_crit']:.1e});  "
        f"Omega(25 Hz) = {o1:.2e} (critic ~{c['omega_25Hz']:g});  Omega(1/yr) = {omega(fyr, c['R0'], c['lam'], box_i):.1e}")
    k3 = omega(f25, 1e-6, 1.0) * 1e-18 * 1.0          # Omega(25Hz) x R0^3 lambda  (exp factor = 1 here)
    need = {name: k3 * box_i / V[name] for name in ('LVK_O3_A3', 'LVK_O3_FLAT')}
    say(f"   Omega(25 Hz) = {k3 * box_i:.3e} / (R0^3 lambda [m^3/s]);  below the O3 limit needs R0^3 lambda > "
        f"{need['LVK_O3_A3']:.2e} (f^3 limit 3.9e-10) or > {need['LVK_O3_FLAT']:.2e} (flat limit 5.8e-9);  critic: ~{c['need_R03lam']:g}")
    say(f"   critic's recalled LIGO limit {c['ligo_recalled']:g}: published values are 5.8e-9 (flat) and 3.9e-10 (f^3) at 25 Hz")
    out['critic'] = dict(u_over_crit=u1, omega25=o1, need_R03lam=need)
    rows = [(1e-8, 1.8e-20, 1.3e-18), (1e-7, 1.8e-23, 1.3e-16), (1e-6, 1.8e-26, 1.3e-14), (1e-5, 1.8e-29, 3.2e-13),
            (4.2e-5, 2.4e-31, 1.8e-14)]
    say('   window rows (sim_edge/results/item1.txt 4b):  R0 [m]  lambda [1/s]  | u/critical (i) | Omega(25 Hz) (i) | Omega(1/yr) (i)')
    best, worst = 1e300, 0.0
    for r0, lo, hi in rows:
        for lam in (lo, hi):
            u = u_over_crit(r0, lam, box_i)
            best, worst = min(best, u), max(worst, u)
            say(f'      {r0:.1e}  {lam:.1e}  |  {u:.2e}  |  {omega(f25, r0, lam, box_i):.2e}  |  {omega(fyr, r0, lam, box_i):.1e}')
    say(f"   smallest / largest u/critical on these rows: {best:.1e} / {worst:.1e}  (reviewer: {TH.REVIEWER['best']:.1e} / {TH.REVIEWER['worst']:.1e})")
    out['rows_best_worst'] = [best, worst]

    # ---- 2. whole window, on the stored map
    mp = np.load(os.path.join(HERE, '..', 'sim_edge', 'results', 'item1_map.npz'))
    lR, lL, left = mp['lR'], mp['G_lr'], mp['G_left'] > 0.5
    cell = (lR[1] - lR[0]) * (lL[1] - lL[0])
    R, L = np.meshgrid(10 ** lR, 10 ** lL, indexing='ij')
    Sg = M0 ** 2 / (4 * (4 * math.pi) ** 1.5 * R ** 3 * L)
    U = box_i * 2 * math.pi * G * C ** 2 * Sg / (8 * math.pi ** 1.5 * R ** 3) * T_AGE / U_CRIT
    kk = 2 * math.pi * f25 / C
    O25 = box_i * T_AGE * 2 * math.pi * G * C ** 2 * Sg * kk ** 3 / (2 * math.pi ** 2) / U_CRIT
    area = left.sum() * cell
    say('\n== 2. the whole regime-G window (stored map, %d x %d grid) ==' % left.shape)
    say(f'   window area {area:.1f} square decades;  u/critical over it: {U[left].min():.2e} .. {U[left].max():.2e}')
    a_tot = (left & (U < TH.TOTAL_ENERGY_MAX_OVER_CRIT)).sum() * cell
    a_tot1 = (left & (U < 1)).sum() * cell
    a_band3 = (left & (O25 < V['LVK_O3_A3'])).sum() * cell
    a_bandf = (left & (O25 < V['LVK_O3_FLAT'])).sum() * cell
    say(f'   source (i), total-energy criterion (u/critical < {TH.TOTAL_ENERGY_MAX_OVER_CRIT:g}): {a_tot:.1f} square decades left '
        f'(even with the limit at 1: {a_tot1:.1f})')
    say(f'   source (i), detector band: Omega(25 Hz) over the window {O25[left].min():.1e} .. {O25[left].max():.1e};  '
        f'below 3.9e-10 (f^3 limit): {a_band3:.1f} square decades;  below 5.8e-9 (flat limit): {a_bandf:.1f}')
    say(f'   pulsar timing: Omega(1/yr) over the window <= {O25[left].max() * (fyr / f25) ** 3:.1e} against {om_ng:.1e} seen: no constraint (f^3 spectrum)')
    out['window'] = dict(area=area, u_min=float(U[left].min()), u_max=float(U[left].max()), left_total=a_tot,
                         left_total_at_1=a_tot1, o25_min=float(O25[left].min()), o25_max=float(O25[left].max()),
                         left_band_f3=a_band3, left_band_flat=a_bandf)

    # ---- 3. the four sources at the critic's point and at the best corner
    say('\n== 3. four sources (l = R0, S_M = S R0^4 so that the conserved records have the old noise at k ~ 1/R0) ==')
    w_abs, b_abs = ver['white_tt_abs']['value'], ver['breathing_pos_abs']
    w_pos = ver['white_pos_over_tt']
    jbest = np.unravel_index(np.where(left, U, np.inf).argmin(), U.shape)
    pts = [('critic point', c['R0'], c['lam']), ('best corner of the map', float(R[jbest]), float(L[jbest]))]
    for name, r0, lam in pts:
        ui = u_over_crit(r0, lam, box_i)
        base = u_over_crit(r0, lam)
        u_tt = base * 4 * 15 / 4 * w_abs
        u_pos_w = u_tt * w_pos
        u_pos_b = base * 11 * 15 / 4 * b_abs
        k25 = kk * r0
        say(f'   {name}: R0 = {r0:.2e} m, lambda = {lam:.2e} /s')
        say(f'      (i) T00-only:         u/critical {ui:.2e} (both energy forms);  Omega(25 Hz) {omega(f25, r0, lam, box_i):.1e} (scalar-polarised)')
        say(f'      (ii) white M_ij:      tensor u/critical {u_tt:.2e} (GR-like form), positive-sum {u_pos_w:.2e};  Omega_tensor(25 Hz) '
            f'{omega(f25, r0, lam, 4 * k25 ** 4 * w_abs):.1e} (f^7)')
        say(f'      (iii) breathing:      tensor 0 (measured < 1e-10), GR-like form 0 (time-step error only), positive-sum {u_pos_b:.2e};  '
            f'Omega_tensor(25 Hz) = 0')
    out['points'] = pts

    # ---- 4. repair (a): time-averaged record
    say('\n== 4. repair (a): time-averaged record ==')
    tav = ver['tavg']['rows']
    say('   box: rate falls as the n_k ratio (' + '; '.join(f"tau {k}: {v['ratio']:.3f}+-{v['theory_sem']:.3f}" for k, v in tav.items())
        + ').  For a running mean or a leaky sum the fall is only (R0 / c tau)^2; a Gaussian or sharp cut gives (R0 / c tau)^3.')
    x_seen = math.sqrt(1 / 0.9 ** 2 - 1)
    tau_max = x_seen / (2 * math.pi * V['GW_F_SEEN'])
    say(f'   upper limit on tau: binaries are seen at {V["GW_F_SEEN"]:g} Hz with the expected amplitude to ~10% [recalled] -> '
        f'tau < {tau_max:.1e} s (leaky sum; similar for the others)')
    lag = V['PSR_PDOT_FRAC'] * V['PSR_PBDOT'] / V['PSR_PB'] / (1.5 * (2 * math.pi / V['PSR_PB']) ** 2)
    say(f'   ESTIMATE, not simulated: a causal average also delays every mass\'s field by ~tau; attraction toward the delayed '
        f'position gives dP/dt / P = 1.5 Omega^2 tau for equal masses (Laplace\'s argument; coefficient checked in c1_lag_check.py).  Hulse-Taylor agreement at 0.2% [recalled] would '
        f'then need tau < {lag:.0e} s unless the cells extrapolate.')
    out['tau_max'] = tau_max
    out['tau_lag_estimate'] = lag
    say('   needed tau [s]:   point                          | total energy < 1e-6 critical: gaussian  sharp  boxcar  leaky | '
        '(POST-HOC, limit 1e-2: gaussian) | Omega(25 Hz) < 3.9e-10: gaussian  boxcar  leaky')
    for name, r0, lam in pts + [('upper edge, R0 = 4.2e-5', 4.2e-5, 1.8e-14)]:
        t = [tau_needed_total(kn, r0, lam, TH.TOTAL_ENERGY_MAX_OVER_CRIT) for kn in ('gaussian', 'sharp', 'boxcar', 'exponential')]
        t2 = tau_needed_total('gaussian', r0, lam, 1e-2)
        b = [tau_needed_band(kn, r0, lam, f25, V['LVK_O3_A3']) for kn in ('gaussian', 'boxcar', 'exponential')]
        say(f'      {name:<28} ({r0:.1e}, {lam:.1e}) | ' + '  '.join(f'{x:.1e}' for x in t) + f' | {t2:.1e} | ' + '  '.join(f'{x:.1e}' for x in b))
    # area of the window where a tau exists: needed (total energy AND band) <= tau_max
    res = {}
    for kn in ('gaussian', 'boxcar'):
        ok = np.zeros_like(left)
        tmin = np.full(left.shape, np.nan)
        for i in range(left.shape[0]):
            for j in np.where(left[i])[0]:
                r0, lam = float(R[i, j]), float(L[i, j])
                tn = max(tau_needed_total(kn, r0, lam, TH.TOTAL_ENERGY_MAX_OVER_CRIT), tau_needed_band(kn, r0, lam, f25, V['LVK_O3_A3']))
                tmin[i, j] = tn
                ok[i, j] = tn <= tau_max
        res[kn] = dict(area=float(ok.sum() * cell), tau_min=float(np.nanmin(tmin)), ok=ok, tmin=tmin)
        say(f'   {kn} kernel: window area with some allowed tau (needed <= {tau_max:.1e} s): {ok.sum() * cell:.1f} of {area:.1f} '
            f'square decades;  smallest needed tau anywhere {np.nanmin(tmin):.1e} s')
    ok_lag = (res['gaussian']['tmin'] <= lag) & left
    say(f'   if the delay estimate applies (tau < {lag:.0e} s): {ok_lag.sum() * cell:.1f} square decades (gaussian kernel)')
    out['repair_a'] = {k: dict(area=v['area'], tau_min=v['tau_min']) for k, v in res.items()}
    out['repair_a']['area_with_lag_estimate'] = float(ok_lag.sum() * cell)
    np.savez_compressed(os.path.join(HERE, 'results', 'repair_a_map.npz'), lR=lR, lL=lL, left=left, U=U, O25=O25,
                        tmin_gaussian=res['gaussian']['tmin'], tmin_boxcar=res['boxcar']['tmin'], tau_max=tau_max)

    # ---- 5. repair (b): breathing record, what it costs (l = R0)
    say('\n== 5. repair (b): conserved breathing record, cost (point-mass integrals, l = R0; window NOT recomputed) ==')
    say('   the record noise is S (k R0)^4 exp(-k^2 R0^2) instead of S exp(-k^2 R0^2): quiet at long wavelengths, same at 1/R0')
    for r0 in (1e-8, 1e-6, 4.2e-5):
        say(f'   R0 = {r0:.1e} m: LISA Pathfinder force noise x {lpf_factor(r0, r0, V["LPF_R"]):.2e} (the lower edge R0^3 lambda >= '
            f'{V["LPF_EDGE"]:.2e} would drop by that factor);  back-action x {backaction_factor(250e-6, r0, r0):.3g} at dx = 250 um, '
            f'x {backaction_factor(0.54, r0, r0):.3g} at dx = 0.54 m, x {backaction_factor(r0 / 100, r0, r0):.4f} for dx << R0')
    r0 = 4.217e-5
    fb, fn = backaction_factor(250e-6, r0, r0), noise_dephasing_factor(250e-6, r0, r0)
    old = 2 * math.sqrt(V['BMV_NOISE_X_LAM'] * V['BMV_BACK_OVER_LAM'])
    new = old * math.sqrt(fb * fn)
    lam_opt_new = math.sqrt(V['BMV_NOISE_X_LAM'] * fn / (V['BMV_BACK_OVER_LAM'] * fb))
    say(f'   headline prediction (1e-14 kg, 250 um, 2.5 s, R0 = 4.2e-5 m): back-action x {fb:.3g}, gravity-noise dephasing x {fn:.3g};  '
        f'smallest total rate over lambda {old:.3f} /s -> {new:.3g} /s, i.e. loss after 2.5 s {1 - math.exp(-2.5 * old):.3f} -> '
        f'{1 - math.exp(-2.5 * new):.2g} (optimum lambda {lam_opt_new:.1e} /s)')
    say(f'   asymptote check: back-action factor -> sqrt(pi) dx / R0 = {math.sqrt(math.pi) * 250e-6 / r0:.3g} for dx >> R0, 4/3 for dx << R0')
    out['repair_b'] = dict(backaction_bmv=fb, noise_bmv=fn, rate_old=old, rate_new=new, loss_old=1 - math.exp(-2.5 * old),
                           loss_new=1 - math.exp(-2.5 * new), lpf=[lpf_factor(r, r, V['LPF_R']) for r in (1e-8, 1e-6, 4.2e-5)])
    json.dump(out, open(os.path.join(HERE, 'results', 'extrapolate.json'), 'w'), indent=1, default=float)
    open(os.path.join(HERE, 'results', 'extrapolate.txt'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
