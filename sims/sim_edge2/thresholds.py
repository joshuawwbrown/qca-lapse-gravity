"""Plan F (edge round 2, Version 2: order A, D, C, B, E): thresholds and pre-registered ablation values.

Written 2026-12-13 before any sim_edge2 code was run (results/thresholds_written.txt holds the time stamp and
md5).  Not tuned to results.  Anything added later goes under AMENDMENTS at the bottom with the reason.
"looked up" = fetched this round (link given); "recalled" = from memory.  G = c = 1 unless stated.
"""
import math

SEED = 20261213

# =====================================================================================================
# ITEM A  cell-level inheritance rule
# =====================================================================================================
# Data.  Lunar ranging: Gdot/G = (-5.0 +- 9.6)e-15 /yr (looked up, https://arxiv.org/abs/2012.12032).
A_GDOT, A_GDOT_SIG, A_H0_PER_YR = -5.0e-15, 9.6e-15, 6.9e-11
A_DLNG_DLNA_MAX = (abs(A_GDOT) + 2*A_GDOT_SIG)/A_H0_PER_YR            # 3.5e-4 (2 sigma), the plan's number
# Redshift tests: Galileo eccentric satellites, fractional deviation (0.19 +- 2.48)e-5 (looked up,
# https://arxiv.org/abs/1812.03711).  Read as: tally (clock rate) and current (pull) agree to 2.5e-5.
A_MISMATCH_MAX = 2.5e-5
A_MOON_HR = 3.844e8/2.998e8*2.2e-18                                   # H0 r / c for the lunar orbit, 2.8e-18

# Rules compared (nu = T level, j = link current, D = tally; e = j + (tally difference across the link)):
#   'copy all'      newborn copies everything, currents copied to the new parallel links, no relaxation
#   'shared+copied' currents shared among the new parallel links (adopted rule 3), tally copied, no relaxation
#   (a) 'relax'     as 'shared+copied', and every tick each link current moves a fraction A_Q towards minus the
#                   tally difference across it
#   (b) 'fixed'     as 'shared+copied', tally multiplied by 2^(-1/3) per bisection (per-cell, on the cell's own clock)
#   (c) 'diffuse'   as 'shared+copied', and every tick the tally moves by A_Q x (divergence of e) (diffusive)
A_Q = 0.5                    # relaxation fraction per tick, (a) and (c)
# --- stage 1: radial chain of unit cells, discrete births (a cell splits in two; outer cells shift out) ---
A_CH = dict(K0=400, sigma_body=4.0, read_r=(40, 80, 160), a_end=2.0, dt=0.5, T0_fast=2.0e4, T0_slow=8.0e4)
#   growth a = (t/T0)^(2/3); the two growth rates are 4x apart.
# Paper predictions written before any run:
#   no relaxation: G_tally/G at a = 2:  copy all -> 0.0,  shared+copied -> 2.0;  d G_tally / d ln a = -+1.74
A_ABL_G = {'copy all': 0.0, 'shared+copied': 2.0}
A_ABL_TOL = 0.10
#   (a): mismatch G_tally/G_current - 1 = +H/kappa (kappa = A_Q per tick): 6.7e-5 at a = 1, 2.4e-5 at a = 2 (fast
#        rate); drift = -1.5 H/kappa; both scale as H^1.
#   (c): same form with kappa -> A_Q/r^2 (in cells): fails once r^2 H > 1.
# PASS for a rule (all four):
A_GEFF_TOL = 0.03            # (1) mean G_tally/G_true over a in [1.5, 2] within this of 1, at every read radius, both rates
A_SCALE_P_MIN = 0.7          # (2) drift and mismatch fall at least as H^0.7 between the two rates (or are below 1e-6)
#                              (3) |d ln G_tally / d ln a| (fit over a in [1.5, 2], r = 80), extrapolated from the slow
#                                  rate to the lunar orbit with the measured power of H (capped at 1) and the measured
#                                  power of r, is <= A_DLNG_DLNA_MAX;   same for the mismatch against A_MISMATCH_MAX
A_RELAX_EXP_MAX = 1.3        # (4) relaxation time of a wrong tally at radius r (static chain, r = 20, 40, 80) grows no
#                                  faster than r^1.3
# pre-registered exponents: (a) 1.0 +- 0.3 (errors leave at c); (c) 2.0 +- 0.3 (the trap)
A_RELAX_EXP = {'relax': 1.0, 'diffuse': 2.0}
A_RELAX_EXP_TOL = 0.3
# (b): exact by construction when read at whole generations.  Per-cell clocks with phases: predicted rms spurious
#      pull from the tally gradient / Newtonian pull at r = 80 >= 1 (about 0.1 r) -> fails as a local rule.
A_B_SPURIOUS_MIN = 1.0
# --- rerun of Test 3 (sim_edge/item3/shells.py subclassed): lump growth read from the tally gradient ---
#   thresholds as in sim_edge: ratio to linear theory within 5%, exponent within 0.03 of 1
A_T3_GROWTH_TOL, A_T3_EXP_TOL = 0.05, 0.03
A_T3_ABL = {'copy everything, no relaxation': -1.50, 'shared current + copied tally, no relaxation': 1.63}
A_T3_ABL_TOL = 0.05
# --- stage 2: 3D, Kuhn torus (3 cubes)^3, labelled bisection levels 9 -> 15, cells = vertices, links = edges ---
A_3D = dict(m=3, L0=9, L1=15, sigma_hops=1.5, ticks_per_level=(100, 400), band=(12, 20))
#   162 * 2^15 = 5.31e6 tetrahedra at level 15: 6% above the plan's 5e6 guide; stated in the report.
#   newborn on a link: T level and tally = mean of the two ends; the two half links keep the link's current;
#   new cross links start with no current.
A_3D_GEFF_TOL = 0.03         # (a): tally read / static solution of the level-15 mesh, in the hop band, slow rate
A_3D_SOLENOID_MAX = 0.01     # (a): rms e / rms j over links in the band
A_3D_ABL_G = 4.0             # no relaxation: tally stays on comoving cells -> a/a0 = 4 at level 15
A_3D_ABL_TOL = 0.6

# =====================================================================================================
# ITEM D  gravity-mediated entanglement
# =====================================================================================================
# Proposal (Bose et al., https://arxiv.org/pdf/1707.06050.pdf, looked up): m = 1e-14 kg, superposition 250 um,
# centres 450 um, 2.5 s.  Phases from G m^2 tau/hbar (1/(d -+ dx) - 1/d): +0.44 and -0.13 rad (plan values, which
# the formula reproduces: 0.439, -0.126).  NOTE: the arXiv text fetched this round prints "~0.7" and "~ -0.2".
D_BOSE = dict(m=1e-14, dx=250e-6, d=450e-6, tau=2.5, density=3500.0)
D_PHASES = (0.44, -0.13)
D_PHASE_TOL = 0.005
D_NEG_DIRECT = 0.5*abs(math.sin((0.439 - 0.126)/2))        # 0.0779: negativity of the direct-coupling state
D_NEG_DIRECT_TOL = 0.002
D_NEG_MAX = 1e-9             # record-coupled rule, exact record-averaged state, both "feels own record" options
D_REF_TOL = 1e-9             # engine vs independent reference, max |d rho|
# Headline (paper estimate BEFORE computing): the vacuum-floor record is noisy gravity; through the new clock
# coupling it dephases one mass at  Gamma_noise ~ pi G^2 m^2 m0^2 dx / (2 (4 pi)^1.5 hbar^2 R0^3 lambda), while the
# burn back-action is  Gamma_back ~ lambda (m/m0)^2 F(R/R0).  The product does not depend on lambda, so
# Gamma_total >= 2 sqrt(product) ~ 1.5 /s at R0 = 4e-5 m and far more at smaller R0.
# Pre-registered expectation: visibility loss, minimised over the surviving regime-G window, is >= 0.9.
# The critic's rough estimate "below 0.03 everywhere" (unverified) is expected to be WRONG.
D_LOSS_MIN_EXPECTED = 0.9
D_CRITIC_ESTIMATE = 0.03

# =====================================================================================================
# ITEM C  strong field: one clock-rate curve
# =====================================================================================================
# metric -F dt^2 + (dr^2 + r^2 dOmega^2)/F, F = f^2, f = exp(-U + c3 U^3), U = M/r.  Not a fit.
C_ZERO = dict(shadow=+0.046, ring_freq=-0.044, damping=-0.044, isco=-0.069)     # c3 = 0, relative to Schwarzschild
C_ZERO_TOL = 0.001
C_SCHW_GRAV = complex(0.37367, -0.08896)     # l = 2 axial gravitational fundamental (recalled; plan quotes 0.3737 - 0.0890i)
C_SCHW_SCALAR = complex(0.48364, -0.09677)   # l = 2 scalar fundamental (recalled)
C_QNM_TOL = 5e-3                             # |omega_code - omega_ref| / |omega_ref|
C_QNM_EIKONAL_BAND = 0.02    # expectation: l = 2 shifts of the model operator within 2 points of the eikonal -4.4%
# Data (looked up): EHT Sgr A*: delta = -0.08 +- 0.09 (VLTI), -0.04 +0.09 -0.10 (Keck), https://arxiv.org/pdf/2311.08680
C_EHT = dict(VLTI=(-0.08, 0.09, 0.09), Keck=(-0.04, 0.10, 0.09))                 # value, minus, plus
# GW250114 (https://arxiv.org/abs/2509.08099v1, body), 90% credible, fundamental l = m = 2:
#   pSEOBNR: delta f = 0.02 +0.02 -0.02, delta tau = -0.01 +0.10 -0.09;  pyRing: 0.09 +0.34 -0.22, -0.14 +0.25 -0.23
C_GW = dict(pSEOBNR=dict(df=(0.02, 0.02, 0.02), dtau=(-0.01, 0.09, 0.10)),
            pyRing=dict(df=(0.09, 0.22, 0.34), dtau=(-0.14, 0.23, 0.25)))
# Acceptance: shadow within 2 sigma of VLTI; delta f and delta tau inside the 90% intervals.

# =====================================================================================================
# ITEM B  dispersion on the crystal mesh (structural)
# =====================================================================================================
B_ISO_TOL = 1e-10            # relative spread of the k^2 coefficient over directions and polarisations
# Rules analysed by exact Bloch expansion on the unit cell at levels 3, 4, 5 (levels mod 3):
#   scalar/light (scattering rule), vertex graph and dual graph: expected PASS (cubic symmetry)
#   matter = scalar rule plus a mass term: same matrix, PASS by construction
#   frame rule (each of the ten tallies is a number in the crystal's own frame, moved by the scalar rule): PASS by construction
#   link rule (link tally = one number per link, combinatorial Hodge operator, unit weights): expected FAIL
#   shape rule (one number per link, moved over links that share a cell): expected FAIL (fewer than 6 massless branches)
B_EXPECT = {'scalar vg': True, 'scalar dg': True, 'frame': True, 'link unit weights': False, 'shape line graph': False}
# LHAASO GRB 221009A (looked up, https://arxiv.org/abs/2402.06009v3): E_QG,2 > 6.9e11 GeV (subluminal), 7.0e11 GeV
# (superluminal), group velocity v = c (1 -+ 1.5 (E/E_QG,2)^2).
B_EQG2_GEV = dict(sub=6.9e11, sup=7.0e11)
B_HBARC_GEV_M = 1.97327e-16

# =====================================================================================================
# ITEM E  entangled partner / interferometer arm in a frozen core
# =====================================================================================================
E_SHIFT_MAX = 1e-9           # Bob's full distribution: total variation between conditions, and vs the reference
E_EXACT = 1e-9
# rules: 'checkin' (baseline: entries clear only when every copy has read them), (i) 'post' (conditioned and
# cleared at posting; frozen copies updated lazily), (ii) 'entry' (settled on entering the core, in the label
# basis: cell, direction and internal index of the entering copy).
# Predictions: fringe visibility of an arm frozen then released (other arm delayed to match):
E_VIS = {'checkin': 1.0, 'post': 1.0, 'entry': 0.0}
# CHSH on a pair whose Alice photon was frozen then released:
E_CHSH = {'checkin': 2*math.sqrt(2), 'post': 2*math.sqrt(2), 'entry': math.sqrt(2)}
# after N pairs with Alice's photon swallowed for good and Bob's detected: entries still on the board / open
# questions (more than one amplitude), per swallowed packet:
E_OPEN = {'checkin': (1, 1), 'post': (0, 1), 'entry': (0, 0)}
E_STREAM_N = 6

# compute budget: 75 minutes in total, 2 cores; each driver appends its wall time to results/timing.txt

# =====================================================================================================
# AMENDMENTS (added AFTER results were seen; the text above is unchanged, md5 in results/thresholds_written.txt)
# =====================================================================================================
# 13:2x  item A  First chain run read the tally gradient at ONE face (r = 40, 80, 160, all even).  Copying leaves a
#                staircase (two children hold the parent's tally), so an even face read 4.0 and an odd face 0.0 where
#                the face average is the predicted 2.0 ('shared+copied'), and 1.0 instead of 0.0 for 'copy all'.
#                Reading changed to the mean over faces r-8 .. r+8; thresholds unchanged.
#                The tally's zero is now at infinity: rule (b) multiplies the tally, so a constant offset (the first
#                run had zero at the chain's edge) was turned into a false gradient of 5-20%.  Drift and mismatch of
#                (a) and (c) are averaged over 4 seeds of the birth phases (single-seed values changed sign).
# 13:3x  item A  Reading window made 16 faces (even: a 17-face window centred on an even face holds 9 even faces and
#                read 2.12 for the staircase whose mean is 2.0).  Scaling with H: the chain's birth-phase noise
#                (about 2e-5 on the mismatch with 4 seeds) is as large as the predicted H/kappa, so criteria (2) and (3)
#                are evaluated with smooth creation (sim_edge shells + relaxation) at two cell sizes 4x apart; the
#                chain's seed-averaged values (12 seeds) are reported next to the paper value.  For smooth creation
#                the extrapolation needs only the power of H x tick (no separate power of r).
# 13:5x  item E  First run had the core windows one tick late (the engine moves a photon in the tick it is emitted),
#                so the copy was already inside when the cell stopped: the hold was 5 ticks, not 4 (no fringes under
#                any rule), and rule (ii) never fired.  Windows corrected so the copy hops INTO a non-ticking cell and
#                is held 4 ticks.  The "already inside when the cell stops" case is kept as an extra row (not
#                pre-registered).  Stale-copy count no longer counts the unselected label of a settled packet.
#                E_OPEN['checkin'] = (1, 1) was mis-stated: a detector that does not click also posts an entry, so a
#                pair leaves 1 or 2 entries (1.5 on average for a two-detector analyser).
