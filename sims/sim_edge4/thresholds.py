"""Plan G (edge round 3, Version 2: order 9, 5, 8): thresholds and pre-registered ablation values.

Written 2026-12-13 before any sim_edge4 code existed or ran (results/thresholds_written.txt holds the time stamp
and md5).  Only the critique's own checks (checks9/tiny.py, funding.py, pileup.py) had been run; where a number
below rests on them it says so.  Not tuned to results.  Anything added later goes under AMENDMENTS at the bottom
with the reason.  "looked up" = fetched this round (link given); "recalled" = from memory, not re-checked.

Rule under test in every item: amplitudes move only by local maps that preserve inner products (unitary on a
fixed set of cells, isometric when cells are born).  Each item carries at least one ablation that breaks it.
"""
import math

SEED = 20261213
EXACT_TOL = 1e-9            # engine vs independent reference, any outcome probability (as in sim_quantum)
ABLATION_FAIL = 0.05        # an ablation "fails as predicted" if it is off by at least this somewhere
NOSIG_TOL = 1e-9            # Bob's exact marginal shift allowed
NORM_TOL = 1e-12            # |norm^2 - 1| allowed for a rule that claims to preserve norm
REGRESS_TOL = 1e-12         # subclass with the new feature off vs the engine it extends

# =====================================================================================================
# SHARED FINDING  per-cell clocks on the board engine (item 5 carries the runs: item5/run_shared.py)
# =====================================================================================================
# World = checks9/pileup.py: Alice's photon in two time bins (cells 12 and 11, moving West) entangled with Bob's
# polarisation; cell (9,6) skips ticks.  Rules:
#   'merge'  FrozenEngine as built in round 2: a copy in a non-ticking cell waits; a copy hopping in gets the same
#            label, so two orthogonal one-photon states become one (not an isometry).
#   'queue'  candidate: the cell stamps each arrival with the number of its own ticks it must sit out (= ticks the
#            cell has missed so far); labels stay distinct, the map is a relabelling (isometry).  The cell then
#            needs memory for as many time bins as it is ticks behind.
# Pre-registered (merge values measured by checks9/pileup.py before this file was written):
S_MERGE_BOB_45 = 1.0        # P(+) for Bob at 45 deg when the cell skips one tick or six; 0.5 without the skip
S_MERGE_BOB_0 = 0.5
#   'merge' on ONE photon in two in-phase time bins (no partner): norm^2 before renormalising = 2; antiphase: 0
S_MERGE_NORM_INPHASE, S_MERGE_NORM_ANTIPHASE = 2.0, 0.0
#   'queue': Bob's largest shift over (no skip, one skipped tick, six skipped ticks) x (0, 22.5, 45 deg) <= NOSIG_TOL;
#            one-photon norm^2 = 1 within NORM_TOL for both phases; every copy leaves the cell (none stuck at the end).

# =====================================================================================================
# ITEM 9  photon bunching, fermions, the one-packet-per-cell cap
# =====================================================================================================
# References: permanents (bosons) and determinants (fermions) of the port-to-port matrix, written in
# item9/reference9.py without importing any engine.  Beam splitter [[t, i r], [i r, t]], t^2 = T.
# Tritter: U[j][k] = exp(2 pi i j k / 3)/sqrt(3).
# T9.0 regression: StatEngine with every new switch off == sim_quantum Engine on the three round-0 HOM worlds
#      (same pol same tick / orthogonal pol / delayed two ticks), bosonic on and off: largest difference <= REGRESS_TOL.
# T9.1 Hong-Ou-Mandel, bosons, T = 0.5, 0.6, 0.8: P(1,1) = (2T-1)^2 = 0, 0.04, 0.36; engine vs permanent <= EXACT_TOL.
T9_HOM = {0.5: 0.0, 0.6: 0.04, 0.8: 0.36}
# T9.2 tritter, three bosons one per input: one per port 1/3; all three in one port 2/9 each; any 2+1 pattern 0.
T9_TRITTER = {'111': 1/3, '300': 2/9, '210': 0.0}
#      also two bosons into inputs 0 and 1 (no closed form registered; engine vs permanent <= EXACT_TOL).
# T9.3 fermion mode (sorted labels, sign of the sorting permutation, a repeated label has amplitude 0):
#      pair at a beam splitter, T = 0.5 and 0.6: P(1,1) = 1;  three at the tritter: P(1,1,1) = 1;
#      two into tritter inputs 0 and 1: each of the three output pairs 1/3.  Engine vs determinant <= EXACT_TOL.
#      Cross-check: distinguishable packets started in the antisymmetrised state give the same counts <= REGRESS_TOL.
T9_FERMI_PAIR, T9_FERMI_TRITTER3, T9_FERMI_TRITTER2 = 1.0, 1.0, 1/3
# T9.4 bosonic masses under burns (the round-D engine asserts against them).  Rule: the burn probability of a cell
#      is b + s * m * n with n the occupation number; the update multiplies a Fock amplitude by sqrt(p_n) or
#      sqrt(1 - p_n); no particle index is used.
#      World: two identical massive bosons meet at splitter 1 (T1), two equal arms, splitter 2 (T = 0.5), counting
#      detectors; one burning cell per arm (one draw each), b = 0, s m = 0.2.
#      Closed form for T1 = 0.5: P(no arm burn) = 1 - 2 s m = 0.6;  P(coincidence) = 1 - s m = 0.8
#      (no burn -> the two-boson state returns to one per port; a burn tells which arm holds both -> 1/2).
T9_BURN_SM, T9_BURN_NOHIT, T9_BURN_COINC = 0.2, 0.6, 0.8
#      Also T1 = 0.6: joint distribution (burn pattern, counts) engine vs Fock reference <= EXACT_TOL.
#      Regression: new engine on a world with distinguishable massive packets == BurnEngine, <= REGRESS_TOL.
#      Ablation (distinguishable massive packets, what round D supported): coincidence differs from the boson value
#      by >= ABLATION_FAIL.
# T9.5 the cap "one packet per mode" (mode = cell, direction, internal index; a cap per cell would forbid two
#      photons crossing in a splitter at all).  Two definitions:
#      'delete'  amplitude of any configuration with two packets in one mode is deleted, the rest renormalised.
#                Pre-registered (checks9/tiny.py): T = 0.6 -> coincidence 1.0 instead of 0.04; T = 0.5 -> norm 0.
T9_CAP_DELETE_COINC_06, T9_CAP_DELETE_NORM_05 = 1.0, 0.0
#      'hold'    of packets about to hop from one mode, one hops and the rest wait a tick (they are not processed
#                by the cell's optics again).  Pre-registered: with one-tick packets (w = 1) this is a relabelling
#                and the per-detector counts equal the permanent (<= EXACT_TOL) at T = 0.5, 0.6 and for the tritter;
#                with two-tick packets (w = 2: each photon in two successive time bins) a held packet and a
#                later time bin get the same label = the merge failure: some outcome probability off by
#                >= ABLATION_FAIL or the norm^2 before renormalising off by >= ABLATION_FAIL.
#      cap off (occupation numbers, any boson count per mode): w = 2 equals the permanent over time-bin modes.
# PASS for item 9: T9.0-T9.4 pass, both caps fail as predicted where predicted, cap off passes at w = 1 and 2.

# =====================================================================================================
# ITEM 5a  amplitudes when cells are born
# =====================================================================================================
# Birth on a link between two parents: (p1, p2) -> (a p1 - e p2, b (p1 + p2), a p2 - e p1),
#   b = sqrt(v/V)/2, s = sqrt(1 - v/(2V)), e = (sqrt(s^2 + 2 b^2) - s)/2, a = s + e   (so e = b^2/(2a)).
#   Baseline v/V = 2/3: a uniform state stays uniform per cell (each of three cells gets sqrt(2/3)).
A5_VFRAC = (0.5, 2/3, 1.0)
A5_ISO_TOL = 1e-15           # |M^T M - 1| and the uniform-state check, each v/V
# Ablations, single birth (checks9/tiny.py): norm^2 of the uniform pair (1,1) and of the alternating pair (1,-1)
A5_COPY = {'uniform': 1.5, 'alternating': 1.0}                       # newborn = mean of parents, parents keep
A5_POSSHARE_ALT = {0.5: 0.75, 2/3: 2/3, 1.0: 0.5}                    # (s p1, b(p1+p2), s p2): uniform keeps 1.0
A5_ABL_TOL = 1e-12
# Growing ring: 256 -> 2048 cells in three generations of 200 ticks, every link gives birth once per generation at
# its own clock phase (uniform random phases, seed SEED; a newborn's links inherit the phase).  Light: right-moving
# Gaussian, sigma 10 cells, wavelength 16 cells, hops every tick.  Matter: two-amplitude walk, theta = 0.3,
# resting Gaussian, sigma 10 cells.  Births act on every amplitude component alike.
A5_RING = dict(N0=256, gens=3, period=200, sigma=10.0, lam=16.0, theta=0.3)
#   isometric rule: |norm^2 - 1| <= NORM_TOL for light and for matter at every tick (so births alone change neither
#                   the photon number nor the matter norm, nor their ratio in any region).
#   secondary (paper estimate e^2 k^2 per doubling ~ 1e-3): share of the light packet's norm outside the smooth band
#                   (|k| > pi/2 of the final ring) <= 1e-2.
A5_SCATTER_MAX = 1e-2
#   copy rule: light norm^2 at the end >= 4 (paper: about N1/N0 = 8);   positive share: light norm^2 loss between
#   0.5% and 5% (paper: about 1.7%), and it fails the alternating single-birth value above.
A5_COPY_RING_MIN, A5_POSSHARE_RING_LOSS = 4.0, (0.005, 0.05)
# Bell pair (|HH> + |VV>)/sqrt2, Alice's H part on a chain where cells are born, V part on a chain where none are,
# Bob analyses at 0, 22.5, 45 deg.  Zero shift is a theorem for any isometry, so this is a code check:
#   isometric rule (20 staggered births under an 8-cell packet): Bob's largest shift <= NOSIG_TOL
#   copy ablation ("a newborn copies the parent it buds from", one-cell packet, one birth): Bob P(H) = 2/3
#   (also reported: mean-of-parents copy on the same one-cell packet, paper 5/9; positive share on the 8-cell packet)
A5_BELL_COPY, A5_BELL_COPY_MEAN = 2/3, 5/9

# =====================================================================================================
# ITEM 5b  evenness of the cell count under the three clock variants (no light)
# =====================================================================================================
# Engine: a copy of sim_timeslice/grow.c with two additions (dump of per-lineage counts; clock rule D).  The copy
# must first reproduce the round-C numbers: variant A on kuhn6_ph, region cv at u = 6.5 = 0.214 (tables.md) within 1e-3.
B5_REPRO = (0.214, 1e-3)
# Start: Kuhn torus 12^3 cubes = 10368 tetrahedra, each its own lineage; blocks = 1 tetrahedron, 1 cube (6),
# 2^3 cubes (48), 3^3 (162), 4^3 (384), 6^3 (1296).  Statistic: cv (sd/mean) of the count per block, at mid-period
# u = 7.5, 8.5, 9.5 (the worst moment), schedule P0 = 60, r = 1.1 as in round C.
B5_BLOCK_SIDES = (1, 2, 3, 4, 6)
# Start phases: (i) independent uniform per start tetrahedron (seed SEED); (ii) one long wave across the box,
# phase = 0.5 + 0.45 sin(2 pi x / 12) by cube (the case "the lineage pattern is as big as the box").
# Clock variants: A inherited phase; B second child + 0.618; C reset at birth;
#                 D (phase-mixing candidate, new) children get phase/2 and (phase+1)/2.
# Threshold on what the sky allows.  Looked up: Planck 2018 X, Table 14, CDI, TT,TE,EE+lowE+lensing, 95% CL:
# 100 beta_iso < 2.5 at k = 0.002/Mpc and < 47 at k = 0.100/Mpc (https://arxiv.org/abs/1807.06211; table read from
# https://www.aanda.org/articles/aa/full_html/2020/09/aa33887-18/T14.html).  Recalled, not re-checked: A_s = 2.1e-9.
# Read as: rms cell-count contrast per log k <= sqrt(beta/(1-beta) * A_s).
B5_AS = 2.1e-9
B5_LIMIT = {0.002: math.sqrt(0.025/0.975*B5_AS), 0.100: math.sqrt(0.47/0.53*B5_AS)}     # 7.3e-6, 4.3e-5
# This reading assumes a cell-count contrast acts like a photon-to-matter (isocurvature) contrast of the same size;
# that mapping is not derived.  The plan's older "1e-5" (CMB evenness, recalled) is the same order.
# Pre-registered:
#   "declines with block size" = fitted slope of log cv against log(tetrahedra per block) over the five sizes above
#   plus the single tetrahedron <= -0.4 (independent phases give -0.5; a pattern as big as the box gives about 0).
B5_SLOPE_MAX = -0.4
#   A, independent phases: single-lineage cv about 0.3 (round C: 0.21-0.30), slope about -0.5 -> declines.
#   A, long wave: does NOT decline (slope > -0.4) -> fails at box scale.
#   C: cv <= 0.003 at every size (round C), but every cell splits in the same tick (count jumps 1.9x in one tick).
#   D: hypothesis, single-lineage cv <= 0.01 at u = 9.5 for BOTH starts (each lineage's phases spread evenly, so the
#      pattern of the start no longer matters); if it fails, report so.
B5_D_CV_MAX = 0.01
#   Verdict for each variant = largest lineage-pattern size (in Mpc) for which cv at the two Planck scales stays under
#   B5_LIMIT, using block side = pi/k.  Whether lineage patterns are that large is not known; say so.

# =====================================================================================================
# ITEM 8  matter-wave gravimeter: motion + gravity (+ burns), off the board engine
# =====================================================================================================
# 1D two-amplitude walk (round 1): per tick, mix (R, L) by [[cos th, i sin th], [i sin th, cos th]], then R hops
# right and L hops left.  Clock rate f(x) = 1 + g (x - x_c); gravity = how f enters the mixing angle.
# Interferometer: two internal states; three local pulses (pi/2, pi, pi/2) that flip the internal state and
# multiply by exp(+-i kappa x): a Kasevich-Chu gravimeter.  Read-out: phase and visibility of the population
# fringe against the phase of the last pulse; the g = 0 run is subtracted.
# Reference ("lattice eikonal"): rays of H(x, k) = arccos(cos theta(x) cos k), action integral, pulse phases
# kappa x at the ray positions, separation phase; written in item8/eikonal.py without the wave code.
# Standard formula: kappa g T^2 (= m g x area / (hbar v) for these arms).  Paper expectation for the walk:
# free fall g theta/tan(theta), so the standard formula is off by about -theta^2/3 plus terms of order v^2.
G8 = dict(N=40000, T=80000, theta0=0.05, kappa=0.0015, g=3.0e-7, sigma0=1265.0, x_c=22000)
G8_THETAS = (0.05, 0.1, 0.2)          # kappa = 0.03 theta, g chosen so that kappa g T^2 = 2.88 rad in each
G8_PHASE_TOL = 1e-3                   # |phase_sim/phase_eikonal - 1|, each theta (numerical target of the plan)
G8_STD_FORMULA = "report sim/standard - 1 against -theta^2/3 (-8.3e-4, -3.3e-3, -1.33e-2); no pass/fail"
G8_VIS_MIN_A = 0.99                   # rule (a) visibility (the pulses leak about v^2/4 per pulse to the other band)
# Data (looked up): neutron COW, discrepancy theory vs experiment at the 1% level (Littrell, Allman, Werner 1997,
# https://doi.org/10.1103/PhysRevA.56.1767, abstract via impact.ornl.gov); atoms, corner cube and caesium atom fall
# alike to 7 parts in 1e9, absolute 3e-9 (Peters, Chung, Chu 1999, https://doi.org/10.1038/23655).
# How the tick rate enters (theta0 = 0.05 geometry; f scaled so that f <= 1, angle per whole tick theta0/f_mean):
#   (a)  fractional gate: angle theta0 f(x) every tick.  Unitary.  PASS = G8_PHASE_TOL, G8_VIS_MIN_A, NORM_TOL.
#   (b)  whole ticks at rate f, per-cell clock phases (random, seed SEED): a cell that does not tick keeps its
#        amplitudes and arrivals are added to them (the board engine's frozen-cell rule).  Pre-registered: fails,
#        norm^2 leaves [0.95, 1.05] within the first 2000 ticks (paper: a slip adds about one cell's share).
G8_B_NORM_FAIL, G8_B_TICKS = 0.05, 2000
#   (b2) whole ticks, norm-preserving variant (added candidate): hops every tick, the mixing step is skipped on the
#        cell's missed ticks (deterministic 0/1 funding).  Unitary.  No paper value: report phase, visibility.
#   (c)  random 0/1 funding: the mixing step is skipped with probability eps(x) = 1 - f(x), independently per cell
#        and tick.  Unitary per run, but the coherent share decays: -ln V = sum over ticks and both arms of
#        (1/2) eps (1 - eps) theta_tick^2 (checks9/funding.py: coefficient 0.96-1.01).  PASS for the prediction =
G8_C_EXP_TOL = 0.10                   # measured -ln(V) within 10% of that sum (one realisation)
#        Extrapolation (computed in checks9/tiny.py from recalled constants): eps = GM/Rc^2 = 6.96e-10 at the Earth's
#        surface, Planck ticks: rate eps theta^2 / t_P = 0.567 /s for Rb-87, 1.33 /s for Cs-133.
#        Data (looked up): caesium atoms held in a spatial superposition for 70 s (Panda et al. 2024,
#        https://arxiv.org/abs/2210.07289).  Pre-registered verdict: (c) excluded if rate x 70 s > 5.
G8_C_RATE = {'Rb-87': 0.567, 'Cs-133': 1.327}
G8_C_HOLD_S, G8_C_EXCLUDE = 70.0, 5.0
# Burns with motion and gravity together: exact density matrix (only the block between the two internal states is
# needed), 1024 cells, theta0 = 0.3, kappa = 0.06, T = 400, g = 1e-4, sigma0 = 36.
# Burn rule (regime G: vacuum floor): each cell c draws once per tick with p_c(x) = b + s m K(c - x), K a Gaussian
# of width R0 summing to 1; amplitudes are multiplied by sqrt(p) or sqrt(1 - p).  Averaged over the record, the
# block is multiplied each tick by F(x - x') = prod_c [sqrt(p_c(x) p_c(x')) + sqrt((1-p_c(x))(1-p_c(x')))].
G8_DM = dict(n=1024, theta0=0.3, kappa=0.06, T=400, g=1.0e-4, sigma0=36.0, b=0.05, sm=0.06, R0=3.0)
# Prediction (exact when the arms differ by a pure displacement, any packet width): visibility factor
# exp(-D), D = - sum over ticks of ln F(separation of the two eikonal rays at that tick).
G8_BURN_EXP_TOL = 0.02                # |(-ln(V_burn/V_noburn))/D - 1|
G8_BURN_PHASE_TOL = 2e-3              # rad: burns must not move the fringe
G8_DM_PHASE_TOL = 1e-2                # relative, gravity phase of the small run vs eikonal
# Ablation: point kernel (R0 -> one cell) - same prediction formula, tolerance not registered (the critique expected
# the blurred kernel to be needed for 2%); report.
# PASS for item 8: (a) passes all three; burn exponent and phase within tolerance; (b) fails as predicted;
# (c) decays as predicted and is excluded by the 70 s hold.

AMENDMENTS = [
    "A1 (shared finding, after the first run of item5/run_shared.py): the one-photon norm test first read 2 under the "
    "'queue' rule because sim_quantum's absorbing edge drops the tick from a lost copy's record, merging two time bins. "
    "QueueEngine now stamps edge records with direction and tick; added, not pre-registered: a Bell test with Bob "
    "analysing after Alice's bins left through the edge, and a regression of QueueEngine against Engine on six round-0 "
    "worlds.  No threshold changed.",
    "A2 (item 5a, after the first run): the fixed-coefficient isometry passed norm and Bell but failed the secondary "
    "scatter criterion (1.25e-2 against 1e-2).  Added candidate 'isovol' (isometry that uses the parents' volumes), a "
    "wavelength scan and a no-stagger control.  A5_SCATTER_MAX unchanged; the fixed rule is reported as failing it.",
    "A3 (item 5b, after the first run): the pre-registered instants u = 7.5, 8.5, 9.5 are special - rule D reads exactly "
    "zero there by construction and rule C is caught either before or after its synchronised split.  Added 40 instants "
    "over one whole period (u = 8.5-9.5), reporting rms and maximum over time.  Thresholds unchanged; both statistics "
    "are reported and a variant counts as 'as predicted' only if both agree.",
    "A4 (item 8, before its first run): packet width set to sqrt(T/theta0) for each theta0 (1265, 894, 632 cells) to "
    "keep the packet off the seam; rule (b) is run for the registered 2000 ticks only.",
]
