"""Pre-registered expectations and limits for Plan M (plans/tenflow_plan.md, "Version 2 after Fable critique").

Written 2026-12-15 BEFORE any script in this folder was run (results/thresholds_written.txt holds the time).
Seen beforehand: the critique scratch only (critique_scratch/chk_mesh2_out.txt: rule 'reflect', lobe loss per radian
1.2-2.1 massless at q = 0.4 and 0.8, 0.45-0.66 massive) and the stored results of sim_composite, sim_sm.
Do not tune these to results.  Anything decided after seeing output is marked POST-HOC where it is used.
"plan" = registered in the plan; "critic" = the critique's conjecture; "mine" = derived by hand here before running.

Picture under test: global ticks, coin angle m f per tick (clock rule), unit hops, f = exp(-U); slower coordinate light
(f^2) comes from MORE CELLS per far-coordinate length, f^-2 per axis.  New cells start new columns at edge dislocations.

What "kappa" is.  The plan asks for beam loss per radian of bend.  Two readings are measured:
  kappa_lobe  the scratch's: share that left the 4-sigma_q lobe of the positive band in the far block (fixed radius in q).
  kappa_tr    mine: transport (momentum-weighted) loss L = 1 - |sum over the spectrum of S(q) v_hat(q)| over all regular
              parts of the mesh (what is left in the dislocated sector counts as lost), minus the same on the undislocated
              mesh, per radian.  Heating/drag is momentum transfer, so the 5e-6 requirement is applied to kappa_tr.
Both = cells of cross-section per dislocation (Burgers vector one cell).

My expectation, by hand (this is what the build tests):
  (a) A dislocation is topological: a wave of wavenumber q gets a phase step q across the half-line behind the core
      (Aharonov-Bohm with flux q/2 pi).  Transport cross-section of that alone: 2 sin^2(q/2)/q -> q/2 cells.  No local start
      rule can remove it for isolated cores; it falls like q^1, not q^2 and not q^0.
  (b) The core adds a monopole source (slot flux cannot be matched locally) of fixed strength; in 2D its cross-section is
      also ~ q for massless waves.  So for 'reflect' and 'Y': kappa_tr ~ (0.5 ... 2) q.
  (c) A better local rule spreads the core: rule 'T' (mine) starts the column with L fractional cells.  A fractional cell
      is a side slot coupled all-pass (unit transmission, no reflection in the row direction, delay l in [0, 1] cells,
      steady amplitude sqrt(l)); the column's own links carry matching partial reflectors, so the positive-energy rest state
      is an exact eigenstate.  Expect: large-angle scattering cut for q L > 1 (kappa_tr ~ 1/(2L) + small), and the q/2 floor
      back for q L < 1.
  (d) So no rule gives a q^2 law, but every rule falls ~ q^1, which is all the heating bound needs if cells are small.
"""
import math

# ============================================================================ geometry of the 2D runs (as the scratch)
GEO = dict(NY=480, NB=1300, SEC=(380, 700), BX_NEAR=360, BX_FAR=560, sig=36.0)
GEO2 = dict(NY=960, NB=2600, SEC=(760, 1400), BX_NEAR=720, BX_FAR=1120, sig=72.0)      # everything x 2 (same number of dislocations at c/2)
C_MAIN, C_DILUTE, C_BIG = 0.1, 0.025, 0.05
Q_MASSLESS = (0.8, 0.4, 0.2, 0.1)                 # plan: three k; mine: a fourth (q = 0.1: wavelength 63 cells ~ spacing of the cores, flagged)
MASSIVE_TH = 0.2
Q_MASSIVE = (0.46, 0.23, 0.115)                   # plan: v ~ 0.45 c at q = 0.23 (scratch); mine: one faster, one slower
RULES = ('reflect', 'Y', 'T8', 'T24')             # plan: reflect, Y;  mine: T (fractional-cell taper of L = 8, 24 rows)

# ---------------------------------------------------------------------------- M2 registered comparisons
M2_SCRATCH = {(0.4, 0.0): (0.09866, 1.459), (0.8, 0.0): (0.09971, 1.513), (0.23, 0.2): (0.09946, 0.527)}   # heading, lobe loss / bend; reflect, golden, c 0.1
M2_SCRATCH_TOL = (2e-4, 5e-3)                     # same algorithm in C: should agree to rounding of the printed digits
M2_NORM = 1e-10                                   # |norm - 1| in every run
M2_HEADING = 0.05                                 # plan: |heading / c - 1| <= 5% for every rule and k at c = 0.1 (golden)
M2_REQUIREMENT = 5e-6                             # plan: kappa below this
# critic's conjecture: for any local start rule kappa stays within 0.3-2 and has no k^2 fall
CONJ_BAND = (0.3, 2.0)
#   mine, lobe reading: 'reflect' and 'Y' stay in the band at q = 0.4 and 0.8 (reflect: seen in the scratch); 'T24' leaves it downwards:
M2_T24_LOBE_MAX = 0.3                             # mine: kappa_lobe(T24) <= 0.3 at q = 0.4 and 0.8
#   mine, transport reading (massless, c = 0.1, q = 0.2, 0.4, 0.8):
M2_TR_EXP_HARD = (0.6, 1.5)                       # mine: log-slope of kappa_tr over q = 0.2 -> 0.8 for 'reflect' and for 'Y' (about 1; "k^2 fall" would be >= 1.7)
M2_K2_FALL = 1.7                                  # a rule "falls like k^2" if its slope is >= this over 0.2 -> 0.8 AND over 0.1 -> 0.4;  mine: no rule does
M2_AB_FLOOR = 0.7                                 # mine: kappa_tr(reflect), kappa_tr(Y) >= 0.7 x 2 sin^2(q/2)/q at q = 0.2, 0.4, 0.8
M2_TR_COEFF = (0.5, 2.5)                          # mine: kappa_tr / q for 'reflect' and 'Y' at q = 0.2, 0.4, 0.8
M2_T24_GAIN = 0.5                                 # mine: kappa_tr(T24) <= 0.5 x kappa_tr(reflect) at q = 0.4 and 0.8
M2_T24_FLAT = True                                # mine: kappa_tr(T24) has a smaller log-slope over 0.2 -> 0.8 than 'reflect' (it sits near 1/(2L) + small)
M2_T_ORDER = True                                 # mine: kappa_tr(T24) <= kappa_tr(T8) at q = 0.4 and 0.8
# single dislocation (rule reflect, T24; q = 0.2, 0.4, 0.8): sigma_tr = (L - L_ref) sqrt(2 pi) sig
M2_SINGLE_REFLECT = (1.0, 4.0)                    # mine: sigma_tr(reflect) / [2 sin^2(q/2)/q]: the phase-step part plus a core of the same order
M2_SINGLE_T24 = 0.6                               # mine: sigma_tr(T24) / sigma_tr(reflect) <= 0.6 at q = 0.4, 0.8
# massive (theta = 0.2):
M2_MASSIVE_FALL = 0.5                             # mine: kappa_tr(reflect) log-slope over q = 0.115 -> 0.46 >= 0.5 (falls with k)
M2_MASSIVE_T24 = 1.0                              # mine: kappa_tr(T24) <= kappa_tr(reflect) at q = 0.46 and 0.23
# rest state (theta = 0.2, small mesh): residual of the uniform positive-energy rest state after one tick
M2_REST_EXACT, M2_REST_Y_MIN = 1e-12, 0.05        # mine: reflect, T8, T24 exact; Y not (its junction changes amplitudes: 1/sqrt2, 1/sqrt2, sqrt2)
# robustness (not pass/fail): arrangement 'random' at q = 0.4; dilute c = 0.025; scaled geometry GEO2 at q = 0.1, 0.2
M2_ROBUST = 2.0                                   # mine: kappa_tr changes by less than this factor between golden / random and between c = 0.1 / 0.025 at q = 0.4
# requirement: at simulated k no rule can meet 5e-6 if (a) holds (kappa_tr >= ~q/2 >= 0.05).  Registered as an expected failure:
M2_REQUIREMENT_MET_AT_SIM_K = False
# heating arithmetic (plan: 1.0e19 x kappa W for Earth in the Sun's field against ~47 TW)
EARTH = dict(M=5.972e24, v=2.978e4, Omega=1.991e-7, c=2.998e8, heat_TW=47.0)

# ============================================================================ M1  1D regression (plan: regression only)
M1_R_STORED, M1_R_TOL = 1.00406, 5e-4             # sim_composite l1: coin world, bond 'opp', phi 0.6, n = 0, m = 0.1, U_off 0.02
M1_R_IDENTITY = 1e-9                              # mine: mesh world (K_cell = f^2 K) gives the same R at K = 0 (chain rule; cannot fail)
M1_SHAPIRO = 0.01                                 # plan: delay / integral of U = 2.00 within 1% (U0 = 0.004)
M1_MASSIVE_LAG = 0.03                             # mine: massive packet (v ~ 0.45): lag behind the flat mesh / ray prediction of H = sqrt(m^2 f^2 + f^4 k^2), within 3%
M1_REDSHIFT = 1e-12                               # rest phase rate = m f per tick: exact
M1_BEND, M1_PERI = 0.01, 0.01                     # plan: rays of the mesh world: bending 4.00, perihelion advance 1.00 x GR (beta = gamma = 1), within 1%
M1_CLOCK_ONLY = (2.0, 1.0/3.0)                    # mine: without the extra cells (H = f sqrt(m^2 + k^2)): bending 2.00, perihelion 1/3, within 1%

# ============================================================================ M3  how packets read the ten totals (statement + algebra)
M3_TRACE = 1e-12                                  # trace reversal of a static mass's energy total 4U gives clock 2U and stretch 2U delta_ij: exact

# ============================================================================ M4a  mesh sourced by a superposed mass (1D)
M4A = dict(X=1600, m=0.1, k=0.05, sig=24.0, x0=400.0, T=1600, xL=800.0, xR=1500.0, w=20.0, U0=(0.02, 0.04, 0.08))
M4A_BRANCH = 1e-12                                # mine: mesh per branch (in superposition with the mass): Bob's distribution independent of Alice's choice
M4A_EXPECT_MIN = 1e-3                             # mine: expectation-sourced mesh: total-variation shift >= 1e-3 at U0 = 0.04 (it signals)
M4A_EXPONENT = (1.6, 2.4)                         # mine: the shift grows as U0^2 (second order: P is not linear in the mesh)

# ============================================================================ M4b  cell insertion under a packet (1D coin world)
M4B = dict(N=1024, m=0.1, sig=40.0, ramps=(1, 4, 16, 64, 256, 1024), k_moving=0.05)
# h = (rise of sum |c_k|^2 E(k) over both bands) / (density at the new cell); lattice energy units.  Earth: heat per particle = 2 dU h.
M4B_SUDDEN_H = (0.1, 3.0)                         # mine: empty new cell, sudden: h of order 1 (half of the hole is in the negative band)
M4B_SUDDEN_NEG = (0.1, 1.0)                       # mine: negative-band share / density
M4B_COPY = (0.02, 1.0)                            # mine: 'copy' (the Y junction's map, psi -> (psi, psi)/sqrt2): h / h(empty)
M4B_RAMP1 = 1e-9                                  # code check: all-pass ramp of one tick = empty new cell
M4B_RAMP_64, M4B_RAMP_1024 = 1e-2, 1e-4           # mine: h(ramp T) / h(sudden) at T = 64 and 1024 (adiabatic birth of a fractional cell)
M4B_RAMP_EXP = 1.5                                # mine: log-slope of h between T = 64 and 1024 at least this
