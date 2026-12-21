"""Plan D, part 1: the allowed window for the rule "random T burns drive gravity".

THE RULE, FORMALISED
  Space is read out in blur volumes V = (4 pi)^(3/2) R0^3 (Gaussian blur of length R0; this
  choice makes the many-weak-burns limit literally the CSL master equation with r_C = R0).
  In a blur volume holding n nucleon masses (m0 each) a burn happens at rate
        nu(n) = b + s1 * n        [1/s]
  s1 = informative burns per nucleon per second ("burn granularity": one informative burn per
  nucleon every 1/s1 seconds); b = occupancy-blind floor per blur volume.
  Earlier rounds fixed "matter burns T, photons none, empty cells jammed": that is b = 0
  (regime P, pure shot noise).  b >> s1 n is kept as a variant (regime G, vacuum floor).
  Gravity is the Newtonian field of the burn record,  M_hat = m0 (dN/dt - b) / s1.
  Each burn or non-burn is a Kraus update of the amplitude table (burn_engine.py).

TRADE-OFF (lower bound; this is what no-signalling costs)
  One draw with click probabilities p1, p0 in two branches multiplies their coherence by the
  Bhattacharyya coefficient BC = sum_r sqrt(P1(r) P0(r)).  For ANY record,
      (mu1 - mu0)^2 <= 4 (1 - BC) [ var1 + var0 + (mu1 - mu0)^2 / 2 ]        (Cauchy-Schwarz)
  so in continuous time, with sigma^2 = variance rate of the record (variance of a T-second
  average = sigma^2 / T) averaged over the two branches and Gamma = coherence decay rate,
      Gamma * sigma^2 >= (signal difference)^2 / 8 .
  For the field a meter reads:  sigma_g >= dg / sqrt(8 Gamma)  [m/s^2 per sqrt(Hz), two-sided;
  the usual one-sided ASD is sqrt(2) larger].  The burn rule sits between 1/8 (floor-dominated)
  and 1/2 (pure shot noise, using the noise of the occupied branch).
  With the amplitude update the rule is exactly no-signalling at ANY burn rate; the price is
  that observed coherence (small Gamma) forces noisy gravity, and precision gravity
  experiments cap that noise.  The window is what is left.

CONVENTIONS
  sigma^2: two-sided variance rate.  One-sided PSD S1 = 2 sigma^2.  LISA Pathfinder quotes the
  one-sided ASD of the DIFFERENTIAL acceleration of two test masses: per test mass
  sigma_TM^2 = S1_diff / 4.

Run: python3 window.py   -> results/window.json, results/window.txt
"""
import json
import math
import os

import numpy as np

import _paths  # noqa: F401
from burn_thresholds import TRADEOFF_CONT_TOL, CONVENTION_FACTOR, MC_TOL, SEED_BASE

G, HBAR, M0, C = 6.674e-11, 1.0546e-34, 1.6605e-27, 2.998e8
FOURPI32 = (4 * math.pi) ** 1.5

# ---------------------------------------------------------------- measured inputs
# status: 'looked up' = fetched this round (link); 'recalled' = from memory, not checked.
INPUTS = [
    ('LPF_ASD', 1.74e-15, 'm/s^2/rtHz', 'LISA Pathfinder differential acceleration noise above 2 mHz, (1.74 +- 0.05) fm/s^2/rtHz',
     'looked up', 'https://www.doi.org/10.1103/PHYSREVLETT.120.061101'),
    ('LPF_M', 1.928, 'kg', 'LISA Pathfinder test mass', 'looked up', 'https://arxiv.org/pdf/1606.03637v2'),
    ('LPF_RHO', 19881.0, 'kg/m^3', 'LISA Pathfinder test-mass density', 'looked up', 'https://arxiv.org/pdf/1606.03637v2'),
    ('HELOU_LAMBDA', 2.96e-8, '1/s', 'published CSL bound from LPF at r_C = 100 nm for S_a = 2.7e-29 m^2 s^-4/Hz (5.2 fm/s^2/rtHz)',
     'looked up', 'https://arxiv.org/pdf/1606.03637v2'),
    ('XRAY_LAMBDA', 5.2e-13, '1/s', 'CSL bound from underground Ge X-ray emission at r_C = 1e-7 m (95%); signal scales as lambda/r_C^2; '
     'paper: strongest bound for r_C <= 1e-6 m', 'looked up', 'https://link.springer.com/article/10.1140/epjc/s10052-021-09556-0'),
    ('COLD_LAMBDA_OVER_RC2', 5e6, '1/(m^2 s)', 'CSL bound from Rb-87 cloud at 50 pK (Kovachy 2015 data), lambda/r_C^2 < 5e6 (95%)',
     'looked up', 'https://arxiv.org/pdf/1605.01891'),
    ('KDTL_N', 25000.0, 'nucleons', 'heaviest molecules interfered, > 25 kDa', 'looked up', 'https://ui.adsabs.harvard.edu/abs/2019NatPh..15.1242F'),
    ('KDTL_TAU', 7e-3, 's', 'their coherence time 7-10 ms (lower value used)', 'looked up',
     'https://arndt.univie.ac.at/research/quantum-foundations/matter-wave-mass-record/'),
    ('KDTL_DX', 266e-9, 'm', 'grating period = delocalisation scale', 'looked up',
     'https://arndt.univie.ac.at/research/quantum-foundations/matter-wave-mass-record/'),
    ('ISL_MIN', 52e-6, 'm', 'shortest separation at which Newton 1/r^2 is verified (Yukawa of gravitational strength excluded '
     'for ranges > 38.6 um)', 'looked up', 'https://arxiv.org/pdf/2002.11761'),
    ('CAT_M', 16.2e-9, 'kg', 'mechanical cat state effective mass', 'looked up', 'https://www.arxiv.org/abs/2211.00449'),
    ('CAT_DX', 2e-18, 'm', 'delocalisation of that cat state', 'recalled', ''),
    ('LPF_SEP', 0.376, 'm', 'LISA Pathfinder test-mass separation', 'recalled', ''),
    ('AI_TAU', 1.0, 's', 'Rb-87 fountain interferometer, 54 cm separation held ~1 s (Kovachy et al. 2015)', 'recalled', ''),
    ('RB_A', 87.0, 'nucleons', 'Rb-87', 'recalled', ''),
    ('GE_RHO', 5323.0, 'kg/m^3', 'germanium density', 'recalled', ''),
    ('BMV_M', 1e-14, 'kg', 'proposed gravity-entanglement test mass (Bose et al. 2017), 250 um, 2.5 s', 'recalled', ''),
    ('MAQRO_N', 1e10, 'nucleons', 'proposed space nanoparticle interferometer (MAQRO-class), ~100 s', 'recalled', ''),
]
V = {k: v for (k, v, *_rest) in INPUTS}


def bernoulli_tradeoff(b, s):
    """Exact per-tick numbers for click probabilities b+s (mass here) and b (not here)."""
    # 1 - BC as a squared Hellinger distance (no cancellation when s << b)
    h2 = 0.5 * ((math.sqrt(b + s) - math.sqrt(b)) ** 2 + (math.sqrt(1 - b - s) - math.sqrt(1 - b)) ** 2)
    gamma = -math.log1p(-h2)
    var1, var0 = (b + s) * (1 - b - s), b * (1 - b)
    sbar = 0.5 * (var1 + var0) / s ** 2          # noise on the occupation estimate, mean of branches
    return gamma, sbar, gamma * sbar, gamma * var1 / s ** 2


def poisson_tradeoff(x):
    """Continuous-time burn rule, x = b / (s1 n): product Gamma * sigma^2 in units of n^2.
    Gamma = (sqrt(b+s) - sqrt(b))^2 / 2 ; sigma^2 (mean of branches) = (2b + s) / (2 s^2)."""
    g = (math.sqrt(x + 1) - math.sqrt(x)) ** 2 / 2
    return g * (2 * x + 1) / 2, g * (x + 1)


def main():
    out = {'inputs': [dict(name=n, value=v, unit=u, what=w, status=st, source=src) for (n, v, u, w, st, src) in INPUTS]}
    lines = []

    def say(s=''):
        lines.append(s)
        print(s)

    # ------------------------------------------------------------ 1. trade-off numerics
    say('== 1. trade-off: Gamma * sigma^2 >= 1/8 (exact Bernoulli per tick; continuous Poisson) ==')
    rows, ok_bound, ok_cont, ok_disc = [], True, True, True
    for b in (0.001, 0.01, 0.1, 0.3, 0.5):
        for ratio in (0.001, 0.01, 0.1, 0.5, 1.0):
            s = ratio * b
            if b + s >= 1:
                continue
            g, sbar, prod, prod1 = bernoulli_tradeoff(b, s)
            rows.append(dict(b=b, s=s, gamma=g, sbar=sbar, product=prod, product_discrete=g * (sbar + 0.25)))
            ok_bound &= prod >= 0.125 * (1 - 1e-12)
            ok_disc &= g * (sbar + 0.25) >= 0.125 * (1 - 1e-12)
            if ratio <= 0.01:
                ok_cont &= abs(prod / 0.125 - 1) <= TRADEOFF_CONT_TOL
    for s in (0.01, 0.1, 0.5):                      # pure shot noise, b = 0
        g = -0.5 * math.log1p(-s)
        prod = g * 0.5 * s * (1 - s) / s ** 2
        rows.append(dict(b=0.0, s=s, gamma=g, sbar=0.5 * (1 - s) / s, product=prod,
                         product_discrete=g * (0.5 * (1 - s) / s + 0.25)))
        ok_bound &= prod >= 0.125 * (1 - 1e-12)
        ok_disc &= g * (0.5 * (1 - s) / s + 0.25) >= 0.125 * (1 - 1e-12)
    pmin = min(r['product'] for r in rows)
    pmax = max(r['product'] for r in rows)
    say(f'  {len(rows)} (b, s) points: product Gamma*S_bar in [{pmin:.5f}, {pmax:.5f}]')
    say(f'  pre-registered check "never below 1/8 at any tick size": {"PASS" if ok_bound else "FAIL"}'
        + ('' if ok_bound else '  <- my threshold was mis-stated: per finite tick the Cauchy-Schwarz bound is '
           'Gamma*(S_bar + 1/4) >= 1/8; the bare 1/8 holds only as dt -> 0'))
    pdmin = min(r['product_discrete'] for r in rows)
    say(f'  corrected finite-tick inequality Gamma*(S_bar + 1/4) >= 1/8 (checked AFTER seeing the failure): '
        f'min {pdmin:.5f}: {"holds" if ok_disc else "VIOLATED"}')
    say(f'  pre-registered check "within {TRADEOFF_CONT_TOL:.0%} of 1/8 for s/b <= 0.01": {"PASS" if ok_cont else "FAIL"}')
    pp = [poisson_tradeoff(x) for x in (0.0, 1.0, 100.0, 1e4)]
    say('  continuous burn rule, floor/signal = 0, 1, 100, 1e4: product (mean-branch noise) = '
        + ', '.join(f'{a:.4f}' for a, _ in pp) + ';  (occupied-branch noise) = ' + ', '.join(f'{c:.4f}' for _, c in pp))
    # Monte Carlo of the continuous Gaussian limit: dy = n dt + sigma dW, Bayes update of the table
    rng = np.random.default_rng(SEED_BASE)
    sig, dt, nstep, ntraj = 2.0, 0.01, 400, 20000
    p = np.full(ntraj, 0.5)
    coh = np.full(ntraj, 0.5)                        # |rho_01| along each record
    truth = rng.integers(0, 2, ntraj)                # record drawn from the mixture = same marginal law
    for _ in range(nstep):
        dy = truth * dt + sig * math.sqrt(dt) * rng.standard_normal(ntraj)
        l1 = np.exp(-(dy - dt) ** 2 / (2 * sig * sig * dt))
        l0 = np.exp(-dy ** 2 / (2 * sig * sig * dt))
        norm = p * l1 + (1 - p) * l0
        coh = coh * np.sqrt(l1 * l0) / norm
        p = p * l1 / norm
    t_end = nstep * dt
    mc_gamma = -math.log(2 * coh.mean()) / t_end
    say(f'  Gaussian-limit Monte Carlo ({ntraj} records, sigma={sig}, T={t_end:g}): Gamma = {mc_gamma:.5f}, '
        f'1/(8 sigma^2) = {1 / (8 * sig * sig):.5f}, ratio {mc_gamma * 8 * sig * sig:.3f}')
    out['tradeoff'] = dict(rows=rows, never_below_prereg=bool(ok_bound), discrete_posthoc=bool(ok_disc), continuum_ok=bool(ok_cont),
                           poisson_products=pp, mc_gamma=mc_gamma, mc_expected=1 / (8 * sig * sig))

    # ------------------------------------------------------------ 2. LISA Pathfinder numbers
    M, rho = V['LPF_M'], V['LPF_RHO']
    L = (M / rho) ** (1 / 3)
    R = L * (3 / (4 * math.pi)) ** (1 / 3)           # equal-volume sphere
    sig2_tm = V['LPF_ASD'] ** 2 / 4                  # per test mass, two-sided
    say('\n== 2. LISA Pathfinder test mass ==')
    say(f'  cube side {L * 1e3:.1f} mm, equal-volume sphere R = {R * 1e3:.2f} mm; per-mass sigma^2 = {sig2_tm:.3e} (m/s^2)^2/Hz')

    def lam_max_backaction(R0, asd=V['LPF_ASD']):
        """CSL (= floor-dominated burn rule) momentum diffusion of a cube with two faces normal to
        the sensitive axis: sigma_F^2 = hbar^2 (gamma/m0^2) Int (d_z rho_s)^2, Int = rho^2 2L^2 / (2 sqrt(pi) R0)."""
        i1 = rho ** 2 * 2 * L * L / (2 * math.sqrt(math.pi) * R0)
        return (asd ** 2 / 4) * M ** 2 * M0 ** 2 / (HBAR ** 2 * FOURPI32 * R0 ** 3 * i1)

    conv = lam_max_backaction(1e-7, 5.2e-15) / V['HELOU_LAMBDA']
    conv_ok = 1 / CONVENTION_FACTOR <= conv <= CONVENTION_FACTOR
    say(f'  convention check: my back-action bound at r_C = 1e-7 m for 5.2 fm/s^2/rtHz = {lam_max_backaction(1e-7, 5.2e-15):.3e} /s; '
        f'published 2.96e-8 /s; ratio {conv:.3f} (required within x{CONVENTION_FACTOR:g}): {"OK" if conv_ok else "NOT OK"}')
    # gravity-record noise integrals for a uniform sphere (analytic) + quadrature check
    iz_all = 8 * math.pi * G * G / (5 * R)           # (1/M^2) Int_all g_z^2 d3y      (regime G)
    iz_in_rho = G * G * M / (5 * R ** 4)             # (1/M^2) Int rho g_z^2 d3y      (regime P, self)
    n = 80
    xs = (np.arange(n) + 0.5) / n * 2 * R - R
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing='ij')
    r2 = X * X + Y * Y + Z * Z
    inside = r2 <= R * R
    gz = G * M * Z / R ** 3
    rho_sphere = M / (4 / 3 * math.pi * R ** 3)
    quad = float(rho_sphere * np.sum(gz[inside] ** 2) * (2 * R / n) ** 3 / M ** 2)
    quad_ok = abs(quad / iz_in_rho - 1) <= MC_TOL
    say(f'  self-noise integral (1/M^2) Int rho g_z^2: analytic {iz_in_rho:.4e}, grid quadrature {quad:.4e} '
        f'(ratio {quad / iz_in_rho:.4f}, tol {MC_TOL:.0%}): {"OK" if quad_ok else "NOT OK"}')
    # end-to-end Monte Carlo of the shot-noise force on the sphere (coarse grid, arbitrary s1 T)
    n2 = 20
    xs2 = (np.arange(n2) + 0.5) / n2 * 2 * R - R
    X2, Y2, Z2 = np.meshgrid(xs2, xs2, xs2, indexing='ij')
    ins2 = (X2 * X2 + Y2 * Y2 + Z2 * Z2) <= R * R
    mcell = rho_sphere * (2 * R / n2) ** 3
    gz2 = (G * M * Z2 / R ** 3)[ins2]
    mean_burns = 50.0                                  # s1 * T * (nucleons per cell)
    counts = rng.poisson(mean_burns, size=(20000, gz2.size))
    fz = ((counts - mean_burns) / mean_burns * mcell) @ gz2      # force from the record's excess mass
    var_pred = float(np.sum((mcell ** 2 / mean_burns) * gz2 ** 2))
    mc_ratio = float(fz.var() / var_pred)
    mc_ok = abs(mc_ratio - 1) <= 4 * math.sqrt(2 / 20000)
    say(f'  shot-noise force Monte Carlo (20000 records, {gz2.size} cells): variance / prediction = {mc_ratio:.4f} '
        f'(4-sigma band +-{4 * math.sqrt(2 / 20000):.3f}): {"OK" if mc_ok else "NOT OK"}')
    out['lpf'] = dict(L=L, R=R, sig2_tm=sig2_tm, convention_ratio=conv, convention_ok=bool(conv_ok),
                      quadrature_ratio=quad / iz_in_rho, quadrature_ok=bool(quad_ok), mc_ratio=mc_ratio, mc_ok=bool(mc_ok))

    # ------------------------------------------------------------ 3. the window vs blur length
    def n_blur(R0, dens):
        return FOURPI32 * R0 ** 3 * dens / M0

    def regime_P(R0):
        lo_self = M0 * iz_in_rho / sig2_tm                         # test mass's own burn noise
        # conservative alternative: ignore the self term, keep only the other test mass's burn
        # noise, on axis at the 0.376 m separation [recalled]
        lo_other = M0 * M * (G / V['LPF_SEP'] ** 2) ** 2 / sig2_tm
        hi = {}
        # Kraus sqrt(s1 n_blur): one nucleon loses coherence at s1 (1 - exp(-dx^2 / 8 R0^2)); for small
        # dx that is half the CSL rate at lambda = s1, so heating bounds map as s1 = 2 A lambda (atom of A
        # nucleons, fewer than one atom per blur volume) and s1 = 4 N_blur lambda (bulk matter).
        hi['KDTL coherence'] = 1 / (V['KDTL_N'] * V['KDTL_TAU'] * (1 - math.exp(-V['KDTL_DX'] ** 2 / (8 * R0 * R0))))
        hi['atom fountain 54 cm [recalled]'] = 1 / (V['RB_A'] * V['AI_TAU'])
        if R0 <= 1e-6:      # isolated atoms: fewer than one per blur volume
            hi['cold-atom heating'] = 2 * V['RB_A'] * V['COLD_LAMBDA_OVER_RC2'] * R0 * R0
            nb = n_blur(R0, V['GE_RHO'])
            if nb >= 100 and R0 >= 1e-10:
                hi['bulk X-ray'] = 4 * nb * V['XRAY_LAMBDA'] * (R0 / 1e-7) ** 2
        return lo_self, lo_other, hi

    def regime_G(R0):
        lo = M0 ** 2 * iz_all / (4 * FOURPI32 * R0 ** 3 * sig2_tm)     # vacuum-floor gravity noise on LPF
        hi = {'LPF back-action': lam_max_backaction(R0),
              'KDTL coherence': 1 / (V['KDTL_N'] ** 2 * V['KDTL_TAU'] * (1 - math.exp(-V['KDTL_DX'] ** 2 / (4 * R0 * R0))))}
        hi['atom fountain 54 cm [recalled]'] = 1 / (V['RB_A'] ** 2 * V['AI_TAU'])
        if R0 <= 1e-6:
            hi['cold-atom heating'] = V['COLD_LAMBDA_OVER_RC2'] * R0 * R0
            hi['X-ray'] = V['XRAY_LAMBDA'] * (R0 / 1e-7) ** 2
        return lo, hi

    say('\n== 3. window vs blur length R0 ==')
    say('  regime P (b = 0; burns only where mass is).  s1 = informative burns per nucleon per second')
    say('    R0 [m]    lower (LPF own-burn gravity noise)   upper (binding experiment)            open?  decades')
    grid = [10 ** e for e in np.arange(-10, -3.75, 0.25)]
    winP, winG = [], []
    for R0 in grid:
        lo, lo_other, hi = regime_P(R0)
        name = min(hi, key=hi.get)
        dec = math.log10(hi[name] / lo)
        winP.append(dict(R0=R0, lo=lo, lo_other_mass_only=lo_other, hi=hi[name], hi_by=name, all_hi=hi, decades=dec))
        if abs(math.log10(R0) - round(math.log10(R0))) < 1e-9:
            say(f'    {R0:8.1e}  {lo:10.2e}                          {hi[name]:10.2e}  ({name:18s})   '
                f'{"open" if dec > 0 else "CLOSED":6s} {dec:6.1f}')
    say('  regime G (vacuum floor dominates; equals CSL(lambda, r_C = R0) with gravity sourced by the record)')
    say('    R0 [m]    lower (LPF vacuum-burn gravity noise) upper (binding experiment)            open?  decades')
    for R0 in grid:
        lo, hi = regime_G(R0)
        name = min(hi, key=hi.get)
        dec = math.log10(hi[name] / lo)
        winG.append(dict(R0=R0, lo=lo, hi=hi[name], hi_by=name, all_hi=hi, decades=dec))
        if abs(math.log10(R0) - round(math.log10(R0))) < 1e-9:
            say(f'    {R0:8.1e}  {lo:10.2e}                          {hi[name]:10.2e}  ({name:18s})   '
                f'{"open" if dec > 0 else "CLOSED":6s} {dec:6.1f}')

    def crossing(win):
        for a, c in zip(win, win[1:]):
            if a['decades'] <= 0 < c['decades']:
                f = -a['decades'] / (c['decades'] - a['decades'])
                return 10 ** (math.log10(a['R0']) + f * (math.log10(c['R0']) - math.log10(a['R0'])))
        return None
    r0P, r0G = crossing(winP), crossing(winG)
    say(f'  window opens at R0 > {r0P:.1e} m (regime P), R0 > {r0G:.1e} m (regime G); '
        f'upper end of R0: Newton 1/r^2 verified down to {V["ISL_MIN"] * 1e6:.0f} um, so R0 < ~{V["ISL_MIN"]:.0e} m '
        f'(proxy: the blur is not a Yukawa term)')
    say(f'  blur-length window: about {math.log10(V["ISL_MIN"] / r0P):.1f} decades (P), {math.log10(V["ISL_MIN"] / r0G):.1f} decades (G)')
    out['window_P'], out['window_G'] = winP, winG
    out['R0_open_P'], out['R0_open_G'] = r0P, r0G

    # ------------------------------------------------------------ 4. numbers at R0 = 1e-7 m
    say('\n== 4. at R0 = 1e-7 m ==')
    lo, lo_other, hi = regime_P(1e-7)
    name = min(hi, key=hi.get)
    s_hi = hi[name]

    def asd_P(s1):                                    # one-sided differential ASD on an LPF-class pair
        return math.sqrt(4 * M0 * iz_in_rho / s1)
    say(f'  regime P: {lo:.2e} < s1 < {s_hi:.2e} /s ({name}); {math.log10(s_hi / lo):.1f} decades.  '
        f'One informative burn per nucleon every {1 / s_hi / 86400:.1f} days to {1 / lo / 3.156e7:.0f} years.')
    say(f'    all upper bounds: ' + ', '.join(f'{k} {v:.2e}' for k, v in hi.items()))
    say(f'    lower bound if the test mass did not feel its own burn noise (other test mass only): {lo_other:.1e} /s')
    say(f'    Compton rate of a nucleon m0 c^2/h = {M0 * C * C / (2 * math.pi * HBAR):.2e} /s: informative burns are '
        f'{M0 * C * C / (2 * math.pi * HBAR) / s_hi:.0e} to {M0 * C * C / (2 * math.pi * HBAR) / lo:.0e} times rarer')
    say(f'    predicted burn-noise floor on an LPF-class pair: {asd_P(s_hi) * 1e15:.2e} to {asd_P(lo) * 1e15:.2f} fm/s^2/rtHz '
        f'(measured {V["LPF_ASD"] * 1e15:.2f})')
    loG, hiG = regime_G(1e-7)
    nameG = min(hiG, key=hiG.get)

    def asd_G(lam, R0=1e-7):
        return math.sqrt(4 * M0 ** 2 * iz_all / (4 * FOURPI32 * R0 ** 3 * lam))
    say(f'  regime G: {loG:.2e} < lambda < {hiG[nameG]:.2e} /s ({nameG}); {math.log10(hiG[nameG] / loG):.1f} decades.')
    say(f'    all upper bounds: ' + ', '.join(f'{k} {v:.2e}' for k, v in hiG.items()))
    say(f'    predicted vacuum-burn noise floor on an LPF-class pair: {asd_G(hiG[nameG]) * 1e15:.2e} to '
        f'{asd_G(loG) * 1e15:.2f} fm/s^2/rtHz')
    # total-noise squeeze for regime G on LPF alone: A lam + B / lam >= 2 sqrt(A B)
    A = sig2_tm / lam_max_backaction(1e-7)
    Bc = loG * sig2_tm
    floor = math.sqrt(4 * 2 * math.sqrt(A * Bc))      # per-mass two-sided 2 sqrt(AB) -> one-sided differential
    say(f'    LPF alone: back-action + gravity noise can never go below {floor * 1e15:.2e} fm/s^2/rtHz '
        f'(reached at lambda = {math.sqrt(Bc / A):.1e} /s), whatever the burn strength')
    out['at_1e-7'] = dict(P=dict(lo=lo, lo_other_mass_only=lo_other, hi=s_hi, hi_by=name, all_hi=hi,
                                 asd_lo_fm=asd_P(s_hi) * 1e15, asd_hi_fm=asd_P(lo) * 1e15),
                          G=dict(lo=loG, hi=hiG[nameG], hi_by=nameG, all_hi=hiG,
                                 asd_lo_fm=asd_G(hiG[nameG]) * 1e15, asd_hi_fm=asd_G(loG) * 1e15))

    # ------------------------------------------------------------ 5. the trade-off for real experiments
    say('\n== 5. coherence vs gravity noise for real experiments (regime P, superposition wider than R0) ==')
    say('  coherence rate Gamma = N s1 (N nucleons);  LPF-class floor = sqrt(4 m0 G^2 M / (5 R^4 s1)).  Eliminating s1:')
    k = math.sqrt(4 * M0 * iz_in_rho)                # ASD = k * sqrt(N tau) if Gamma tau = 1
    say(f'    ASD_floor >= {k * 1e15:.3e} fm/s^2/rtHz * sqrt(N * tau_coh / 1 s)   [seeing coherence for tau_coh on N nucleons]')
    exps = [('25 kDa molecules, 7 ms (done)', V['KDTL_N'], V['KDTL_TAU']),
            ('1e7 amu nanoparticle, 1 s', 1e7, 1.0),
            ('1e9 amu nanoparticle, 10 s', 1e9, 10.0),
            ('MAQRO-class 1e10 amu, 100 s [recalled]', V['MAQRO_N'], 100.0),
            ('gravity-entanglement mass 1e-14 kg, 2.5 s [recalled]', V['BMV_M'] / M0, 2.5)]
    tab = []
    say('    experiment                                        N*tau [nucleon s]  V_max = exp(-N s1_min tau)   floor needed if V seen [fm/s^2/rtHz]')
    for nm, N, tau in exps:
        vmax = math.exp(-N * lo * tau)
        need = k * math.sqrt(N * tau) * 1e15
        tab.append(dict(name=nm, N=N, tau=tau, Ntau=N * tau, V_max=vmax, floor_needed_fm=need,
                        closes=need > V['LPF_ASD'] * 1e15))
        say(f'    {nm:50s} {N * tau:10.2e}        {vmax:10.3g}                  {need:10.3g}'
            + ('   > measured 1.74: would close regime P' if need > V['LPF_ASD'] * 1e15 else ''))
    ntau_close = (V['LPF_ASD'] / k) ** 2
    say(f'  regime P closes when coherence is shown for N * tau > {ntau_close:.2e} nucleon seconds '
        f'(= {ntau_close * M0:.1e} kg s) across more than R0; today {V["KDTL_N"] * V["KDTL_TAU"]:.0f}.')
    say(f'  16 ug cat state: displacement {V["CAT_DX"]:.0e} m [recalled] << R0, suppressed by (dx/R0)^2 ~ '
        f'{(V["CAT_DX"] / 1e-7) ** 2:.0e}: no constraint.')
    out['experiments'] = tab
    out['Ntau_close'] = ntau_close
    out['asd_coeff_fm'] = k * 1e15
    out['checks'] = dict(tradeoff_never_below_prereg=bool(ok_bound), tradeoff_discrete_posthoc=bool(ok_disc),
                         tradeoff_continuum=bool(ok_cont), convention=bool(conv_ok), quadrature=bool(quad_ok),
                         shot_noise_mc=bool(mc_ok))
    say('\nnumerical checks: ' + ', '.join(f'{k}={"PASS" if v else "FAIL"}' for k, v in out['checks'].items()))

    os.makedirs('results', exist_ok=True)
    json.dump(out, open('results/window.json', 'w'), indent=1)
    open('results/window.txt', 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
