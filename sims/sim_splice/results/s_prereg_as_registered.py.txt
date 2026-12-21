"""PRE-REGISTRATION for Plan S: does a smooth local splice drive the beam loss kappa below the Earth-heating bound 2.3e-6?

Written 2026-12-15 BEFORE any wave was propagated through a new rule (results/prereg_written.txt holds the time; this script
only does algebra on the rule matrices and writes results/prereg_algebra.json).  Do not tune to results; anything decided
after seeing output is marked POST-HOC where it is used.  "caller" = the hypothesis I was given; "mine" = derived here.

Seen beforehand (all of it stated so the reader can discount it):
  * sim_tenflow results m1-m4 (the task's starting point), in particular W16r: kappa_tr 0.50, 0.046, 0.033, 0.022 at q = 0.8 .. 0.1,
    W16r / W32r at q = 0.4: 0.046 / 0.032, core scan sigma_tot of reflect = 1.00 cell at every q and of W16r falling like q.
  * code-regression runs of the OLD rules only (scratch/reg_check.py, scratch/diag1.py): reflect and W16r core scans at q = 0.1, 0.05
    reproduce the stored numbers to all digits; with the NEW row-by-row valley reading W16r gave sigma_inter 3.8e-5 (q 0.1) and
    1.7e-5 (q 0.05), i.e. BELOW its single-pass out-of-valley power (2.9e-4) and still falling with q.  This is why H2 below is
    registered as "falls like q" and not as "flattens at the single-pass tail".
  * algebra on the new rule matrices (scratch/proto*.py): hop statistics and single-pass Fourier tails (no wave propagated).

Rules under test: 'S-<profile>-<L>' (s_lib.py): one-row splice of L columns into L + 1; orthonormalised linear interpolation with
displacement profile lin (kinks), cos (raised-cosine density) or gauss (Gaussian density, sigma = L/10); rest state made exact by
a NEW local fix (exp of a nearest-neighbour generator) instead of sim_tenflow's whole-block rotation.

Readings
  core scan  one column start, wave running ALONG the columns (uniform across them): cross-sections in cells per start
       sigma_inter  scattered power at |q_x| > pi/4 (row-by-row Fourier transform; other valleys K_x = +-pi/2, pi)   [inter-valley]
       sigma_gamma  scattered power inside the Gamma box, 2D reading with tapered rows; sigma_gamma_tr transport-weighted [intra-valley]
  sector run 47 starts, wave ACROSS the columns (the geometry that defines kappa = loss per radian of bend):
       kappa_tr     transport loss per radian (sim_tenflow's definition; the 2.3e-6 bound is applied to it)
       kappa_inter  power outside the Gamma box of the regular blocks per radian (tapered edges)                       [inter-valley]
       kappa_intra  transport loss inside the Gamma box per radian (tapered edges)                                     [intra-valley]
  Cores are placed in columns (444, 636) (sigma 36) / (888, 1272) (sigma 72) so that a 128-column block stays inside the old sector.

Algebraic predictors (computed below from the rule matrix alone, for a plane wave exp(i q column) passing the block once):
  D(rule, q)   spectral density of the outgoing pattern at the valley separations K_x = +-pi/2, pi  ("Fourier tail at the valley separation")
  S1(rule)     power that leaves the uniform wave in one passage at q = 0: transmitted non-uniform part + reflected part

HYPOTHESES
 H1 (caller) inter-valley conversion follows the Fourier tail of the splice at the valley separation:
      at fixed q, sigma_inter / D is the same constant for every profile and every L (within a factor 3 either way of the
      geometric mean), wherever sigma_inter is above the reading floor.  Consequences registered separately:
      lin: power law, log-slope of sigma_inter in L between -1.5 and -2.5;  cos: steeper power law, slope between -5 and -8;
      gauss: faster than any power law: sigma_inter(32)/sigma_inter(16) < 1e-3  (D ratio 1.8e-5).
 H2 (mine)  at fixed rule the inter-valley part FALLS with q roughly like q (2D phase space of the other valleys' cones at the
      wave's energy), it does not flatten at the single-pass out-of-valley power: log-slope of sigma_inter in q between 0.7 and 1.5
      from q = 0.1 to the lowest q.   Rival (not expected): slope < 0.3 = a q-independent floor.
      Exception expected (seen in sim_tenflow): 'reflect' stays at 1 cell for every q.
 H3 (caller + mine) intra-valley loss falls with wavelength: for q L <= 0.4 (L <= 16 at q = 0.025) sigma_gamma falls like q
      (slope 0.7 .. 1.3 between q = 0.05 and 0.025) with the same prefactor for every profile and L (within a factor 2; a point-like
      impedance step of one cell);  for q L >> 1 (q = 0.4, L = 64, 128) it saturates at the single-pass value: sigma_tot / S1 in (0.6, 1.5).
 H4 (mine)  sector runs at q = 0.4: kappa_tr = S1 within a factor 2 for L >= 16, so kappa_tr falls only like 1/L at fixed q
      (seen for W16r, W32r: 0.046, 0.032 against S1 = 0.028, 0.015 - 0.023).  kappa_inter / mean(D_up, D_down)(q = 0.4) constant within a
      factor 3 where kappa_inter > 3e-6 (reading floor from the reference run, about 6e-7).
 H5 (mine)  the bound kappa_tr < 2.3e-6 is NOT met at any simulated q (intra-valley loss ~ q or ~ 1/L dominates); inter-valley alone
      is below 2.3e-6 in the core scan at the lowest q for cos L >= 32 and gauss L >= 32.
 H6 (mine)  rest state exact (residual <= 1e-12) for every S rule.  Locality (algebra, already computed, reported not tested):
      the share of probability moving more than one cell does not vanish with L (mean 1 - 5 %, worst input slot 4 - 18 %) and the
      reach of the rule grows like sqrt(L): this family is NOT a unit-hop rule.
 H7 (mine)  massive packets (coin angle 0.2 and 0.1): the valleys at (+-pi/2, +-pi/2) stay massless, so a massive wave of energy E
      converts into them with a phase space ~ E instead of ~ q: sigma_inter x v_group is independent of q within a factor 2
      (i.e. sigma_inter grows like 1/v for slow packets) and doubles with the mass (ratio 1.4 .. 2.8 at equal v/c);
      the L-dependence is the same Fourier tail (sigma_inter / D constant within a factor 3 across rules).
      Sector runs: kappa_tr(massive) within a factor 2.5 of kappa_tr(massless, q = 0.4) at the same rule.
"""
import json
import os
import time

import numpy as np

import s_lib as S

HERE = os.path.dirname(os.path.abspath(__file__))
BOUND = 2.3e-6

# ---------------------------------------------------------------------------- geometry
GEOA = dict(NY=480, NB=1300, SEC=(444, 636), BX_NEAR=360, BX_FAR=560, sig=36.0)        # cores kept 64 columns inside the old sector
GEOB = dict(NY=960, NB=2600, SEC=(888, 1272), BX_NEAR=720, BX_FAR=1120, sig=72.0)      # everything x 2
GEO_OLD = dict(NY=480, NB=1300, SEC=(380, 700), BX_NEAR=360, BX_FAR=560, sig=36.0)     # sim_tenflow's, for regression
C_A, C_B = 0.1, 0.05
LS = (4, 8, 16, 32, 64, 128)
S_ALL = [f'S-{p}-{L}' for p in S.PROFILES for L in LS] + ['S-gauss-12', 'S-gauss-20', 'S-gauss-24', 'S-cos-12', 'S-cos-24']

# ---------------------------------------------------------------------------- job lists (fixed here)
SCAN_Q = (0.4, 0.2, 0.1, 0.05)
SCAN_RULES = ['reflect', 'W16r'] + S_ALL
SCAN_LOW = ['reflect', 'W16r', 'S-lin-8', 'S-lin-32', 'S-lin-128', 'S-cos-8', 'S-cos-16', 'S-cos-24', 'S-cos-32', 'S-cos-64',
            'S-gauss-16', 'S-gauss-24', 'S-gauss-32', 'S-gauss-64']                     # also at q = 0.025
SCAN_LOWEST = ['S-cos-16', 'S-lin-32']                                                  # also at q = 0.0125
SCAN_MASSIVE_RULES = ['reflect', 'S-cos-8', 'S-cos-16', 'S-cos-32', 'S-gauss-16', 'S-gauss-32', 'S-lin-32']
SCAN_MASSIVE = [(0.2, 0.23), (0.2, 0.115), (0.2, 0.0575), (0.1, 0.115), (0.1, 0.0575)]  # (coin angle, q)


def scan_jobs():
    jobs = [(r, q, 0.0) for r in SCAN_RULES for q in SCAN_Q] + [(r, 0.025, 0.0) for r in SCAN_LOW] + [(r, 0.0125, 0.0) for r in SCAN_LOWEST]
    return jobs + [(r, q, th) for r in SCAN_MASSIVE_RULES for th, q in SCAN_MASSIVE]


def sector_jobs():
    j = [('A', 0.0, 0.4, 0.0, 'reflect'), ('A', C_A, 0.4, 0.0, 'reflect'), ('A', C_A, 0.4, 0.0, 'W16r'), ('OLD', C_A, 0.4, 0.0, 'W16r'), ('OLD', C_A, 0.4, 0.0, 'S-cos-16')]
    j += [('A', C_A, 0.4, 0.0, r) for r in S_ALL if r not in ('S-cos-12', 'S-cos-24')]
    j += [('A', 0.0, 0.2, 0.0, 'reflect')] + [('A', C_A, 0.2, 0.0, r) for r in ('S-cos-8', 'S-cos-16', 'S-cos-32', 'S-cos-64', 'S-cos-128', 'S-gauss-16', 'S-gauss-32',
                                                                             'S-gauss-64', 'S-gauss-128', 'S-lin-32', 'S-lin-128')]
    j += [('A', 0.0, 0.8, 0.0, 'reflect')] + [('A', C_A, 0.8, 0.0, r) for r in ('S-lin-128', 'S-cos-128', 'S-gauss-128', 'S-cos-16', 'S-cos-32', 'S-gauss-32')]
    for q in (0.46, 0.23):
        j += [('A', 0.0, q, 0.2, 'reflect')] + [('A', C_A, q, 0.2, r) for r in ('reflect', 'S-cos-8', 'S-cos-32', 'S-cos-128', 'S-gauss-32')]
    j += [('B', 0.0, 0.1, 0.0, 'reflect')] + [('B', C_B, 0.1, 0.0, r) for r in ('S-cos-128', 'S-gauss-128', 'S-cos-32')]
    return j


# ---------------------------------------------------------------------------- registered numbers
H1_RATIO = 3.0
H1_SLOPE_LIN, H1_SLOPE_COS, H1_GAUSS_DROP = (-2.5, -1.5), (-8.0, -5.0), 1e-3
H2_SLOPE, H2_RIVAL = (0.7, 1.5), 0.3
H3_SLOPE, H3_PREF, H3_SAT = (0.7, 1.3), 2.0, (0.6, 1.5)
H4_KTR, H4_RATIO, H4_FLOOR = 2.0, 3.0, 3e-6
H6_REST = 1e-12
H7_V, H7_MASS, H7_RATIO, H7_SECTOR = 2.0, (1.4, 2.8), 3.0, 2.5
SCAN_FLOOR = 1e-9                                 # mine: sigma_inter readings below this are treated as "at the floor" (not used in ratios)


def algebra():
    out = {}
    for r in ['W16r'] + S_ALL:
        hs, reach = S.hop_stats(r)
        sp0, sp4, sp2, sp8 = S.single_pass(r, 0.0), S.single_pass(r, 0.4), S.single_pass(r, 0.2), S.single_pass(r, 0.8)
        J, x, L = S.rule_block(r)
        out[r] = dict(L=L, hop={str(d): v for d, v in hs.items()}, reach=reach,
                      D0=sp0['up']['dens'], oov0=sp0['up']['oov'], S1=sp0['up']['nonuni'] + sp0['up']['refl'],
                      S1_down=sp0['down']['nonuni'] + sp0['down']['refl'], refl0=sp0['up']['refl'],
                      D_q={'0.2': 0.5*(sp2['up']['dens'] + sp2['down']['dens']), '0.4': 0.5*(sp4['up']['dens'] + sp4['down']['dens']),
                           '0.8': 0.5*(sp8['up']['dens'] + sp8['down']['dens'])},
                      rest_alg=float(np.abs(J @ np.ones(2*L + 1) - 1).max()), orth=float(np.abs(J @ J.T - np.eye(2*L + 1)).max()))
    return out


if __name__ == '__main__':
    t0 = time.time()
    alg = algebra()
    with open(os.path.join(HERE, 'results', 'prereg_algebra.json'), 'w') as f:
        json.dump(alg, f, indent=1)
    print('rule          D(q=0)     oov(q=0)   S1        D(q=0.4)   | prob. moving > 1, 2, 4, 8 cells (worst input slot) | reach(1e-6) | rest (algebra)')
    for r, a in alg.items():
        print(f"{r:12s}  {a['D0']:.2e}  {a['oov0']:.2e}  {a['S1']:.2e}  {a['D_q']['0.4']:.2e}   | " + '  '.join(f"{a['hop'][d][1]:.1e}" for d in ('1', '2', '4', '8'))
              + f"  | {a['reach']:3d} | {a['rest_alg']:.1e}")
    print(f'{len(scan_jobs())} scan jobs, {len(sector_jobs())} sector jobs;  algebra {time.time() - t0:.0f} s')
