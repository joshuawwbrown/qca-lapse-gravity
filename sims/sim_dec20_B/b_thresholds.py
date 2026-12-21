"""Test B pre-registration (plan round_dec20_plan.md, 'Version 2 after Fable critique', plus the coordinator's addition of 21 Dec: 90-degree
and three-way splits, and superpositions of mass/energy).  Written BEFORE any run of b1..b5 (timestamp in results/thresholds_written.txt).
Seen when writing: the plan, the critique scratch outputs (theater.py, r4_lp.py, bubble1d.py, arith.py), REVIEW.md, dec20_sources.md, test A.
'plan' = stated in plan V2 or produced by the critique scratch; 'mine' = my own expectation.

Rules (what sources the field U felt by other matter when a source is in a superposition of places):
  R0   rule 22 of REVIEW.md: U is built from the classical record of random burns; every draw is a weak measurement of the source (Kraus update)
  R1a  mean field, the mean conditioned on posted board entries        R1b  mean field, never conditioned
  R2   one U per branch (U controlled on the source's place)           R3   R2 + state-independent dephasing of the place at rate lambda
  R4   U from a hidden place h drawn at the split                      R5a  U from the last resolved place; jumps everywhere on a posting
  R5b  same, the jump spreads from the posting at c                    R6a  R2, but cells where the versions differ by < eps hold their mean
  R6b  R6 with 'sampled branch + board entry' as the merged value (= the source is resolved at the first merge)
"""
import math

# ------------------------------------------------------------------------------------------------ B1 theater (b1_theater.py)
# one 1D kernel, field enters the coin angle only, U0 <= 0.01 (plan V2); geometry of sim_tenflow M4a without the mesh
TH1 = dict(N=1600, m=0.1, k=0.05, sig=24.0, x0=400.0, T=1600, xL=800.0, xR=1500.0, xO=1150.0, w=20.0, U0=(0.00125, 0.0025, 0.005, 0.01))
ANGLES = (0.0, math.pi/8, math.pi/4)             # Bob recombines the source at these angles and records (probe cell, port) jointly
FLOOR = 1e-12                                    # plan: R2 / R0 / R3 "at numerical floor for signalling": total-variation distance <= this
R1A_EXP = (1.7, 2.3)                             # plan: R1(a) TV of the PROBE distribution ~ U0^2 (critique: 1.98, 1.96, 1.93 with the mesh)
R1A_SIZE = (1e-5, 1e-2)                          # mine: R1a probe-only TV at U0 = 0.01 in this range (critique 4.4e-4 with the mesh; no mesh here)
R1A_JOINT_EXP = (0.8, 1.2)                       # mine: R1a TV of the JOINT (probe, port at angle 0) statistics ~ U0^1.  Reason: with Z the probe
#                                                  distribution is correlated with the place Bob finds, with X (mean field) it is not.
R5A_EXP = (0.8, 1.2)                             # plan: R5a TV ~ U0 (critique 0.98, 0.97, 0.93)
R4_LP = (0.2071, 0.002)                          # plan: R4, h read perfectly, Bob angles {0, pi/8}: smallest summed TV over ALL completions = 0.2071
R4_MIN = 0.2                                     # plan: "R4 >= 0.2"
R4_WEAK = 0.02                                   # mine: R4 with the weak probe, completion 'outcomes by the Born rule, blind to h': TV at angle 0 =
#                                                  0.5 x TV(P_L, P_R) within this relative error (first order in U0)
R5B = dict(far=2000, near=0, x_alice=400.0, near_min=1e-6)   # mine: posting at the end of a spur `far` cells long: TV <= FLOOR (never arrives);
#                                                  posting on the ring next to the probe: TV >= 1e-6 (a signal inside the light cone, allowed)
R6 = dict(eps_over_U0=0.1, cond_exp=(1.5, 2.5))  # mine: R6a (mean never conditioned): TV <= FLOOR; R6a with the merged mean conditioned on postings
#                                                  signals, probe-only TV ~ U0^2; R6b: TV <= FLOOR and source visibility <= 1e-9
R3_LAMBDA_T = 1.0
R0 = dict(K=4, p0=0.2, p1=0.7)                   # burn toy: K epochs, one draw per blur cell (at L and at R) per epoch, hit probability p1 where the
#                                                  mass is, p0 elsewhere; field in epoch j = U0 x sum_c (hits_c/j - p0)/(p1 - p0) x shape_c (0 in epoch 0)
# (b) visibility V of the source against the probe's which-path knowledge D (trace distance of the probe states for 'field from L' / 'from R')
VD_TOL = 1e-9                                    # mine: R2: V^2 + D^2 = 1; R1a/R1b/R5: V = 1 and D = 0; R3: V = exp(-lambda T) V(R2);
#                                                  R0: V = [sqrt(p0 p1) + sqrt((1-p0)(1-p1))]^(2K); all within this tolerance
#                                                  mine: R4: V = 1 and D > 0, so V^2 + D^2 > 1 (the which-path bound is broken: the root of its signalling)
# (c) two superposed masses (BMV / QGEM toy): static source places a1, a2; second mass in two rest packets b1, b2
GIE = dict(N=1024, m=1.5, sig=12.0, T=2000, a=(400.0, 480.0), b=(560.0, 640.0), w=20.0, U0=0.01)
GIE_R2 = 0.10                                    # mine: R2 negativity = 0.5 |sin(dphi/2)|, dphi from m T (e^-U) at the packet centres, within 10%
GIE_ZERO = 1e-9                                  # mine: R1a, R1b, R4, R5a, R0, R6b: negativity <= this (the field is one classical function per run)
GIE_R3 = 0.01                                    # mine: R3: negativity = exp(-lambda T) x R2 within 1%
BMV_NEG = (0.0779, 0.001)                        # plan / REVIEW.md: Bose et al. phases +0.439 and -0.126 rad give negativity 0.0779

# ------------------------------------------------------------------------------------------------ B2 splits (b2_split.py)
# (i) 1D two-body walk: heavy source in two packets at +-d around a test mass at the centre; field in the test mass's coin angle
TWO = dict(N=512, ms=1.4, sig_s=10.0, d=60, mp=1.2, sig_p=14.0, w=20.0, T=1200, U0=(0.000625, 0.00125, 0.0025, 0.005, 0.01))
TWO_CONS = 1e-9                                  # mine: R2: total momentum conserved in each branch and in the superposition; mean test-mass kick = 0
TWO_STATIC = 0.05                                # mine: R2: test-mass kick in one branch = the kick from a static source packet within 5%
TWO_EXP = (1.8, 2.2)                             # mine: R2: 1 - purity of the test mass ~ U0^2, and 1 - V (source visibility) ~ U0^2, on the three weakest
#                                                  fields (AMENDED before any run of b2: two weaker fields added; at U0 = 0.01 the kick m U' T = 0.043
#                                                  exceeds the momentum spread 0.036, so the top of the range is not perturbative)
R0_SPLIT = dict(epochs=64, p0=0.2, p1=0.7, runs=20000, seed=7)   # R0 in the 2D impulse model: per run a branch j* is realised with probability w_j (the
#                                                  burn record selects it); each epoch one draw per branch place; the field is the running estimate.
#                                                  mine: mean kick given j* = K n_j* (1 - 1/epochs) within 3 standard errors; no entanglement (0 by construction)
TWO_R1 = 1e-9                                    # mine: R1 (mean field of both packets): test-mass kick <= this (pulls cancel)
# (ii) 2D impulse model (coordinator's addition): branches at angles (weights); K = single-branch kick, sigma_p = test-mass momentum spread
SPLITS = {'180': ((0.0, 180.0), (0.5, 0.5)), '90': ((0.0, 90.0), (0.5, 0.5)), '3way': ((0.0, 90.0, 180.0), (0.3, 0.4, 0.3))}
SPLIT_TOL = 1e-6                                 # mine: mean-field kick / K = 0 (180), 1/sqrt(2) along the diagonal (90), 0.4 along 90 degrees (3-way);
#                                                  R2 mean kick equals the mean-field kick (same first moment), all within this tolerance on a 2D grid
SPLIT_SPOTS = dict(K_big=6.0, K_small=0.5)       # mine: R2/R3/R4/R0 at K = 6 sigma_p: as many separate spots as branches, weights = |c_j|^2 within 1e-3;
#                                                  at K = 0.5 sigma_p one spot.  R2 entanglement entropy at K = 6 sigma_p = Shannon entropy of the
#                                                  weights (1 bit; 1.571 bits) within 1%; 0 for R1, R4, R5, R0.

# ------------------------------------------------------------------------------------------------ B3 cost (b3_cost.py)
GRAV_N = {'1e-14 kg, 100 um, 1 /s': 2.6e-63, 'planetoid 1e20 kg, 1 m, 1 /s': 2.6e21}    # plan: gravitons ~ (m/m_P)^2 (d w/c)^4, +-10%
BUBBLE_DECAY = 0.01                              # plan: in 1D the difference pulse never decays: max |difference| equal at t = 600 and 3200 within 1%
R6_NUM = dict(qgem_surface=7.4e-36, clock=7.6e-21, nucleon=2.0e-61, tol=0.1)   # plan: numbers in U units
R6_LINEAR = 1e3                                  # mine: 1e6 sources each 0.3 eps: rounded one by one the register holds 0; with carry N x 0.3 eps within 1 eps

# ------------------------------------------------------------------------------------------------ B4 window (b4_window.py)
DP = dict(cluster_rate=(1.5e-11, 0.25), qgem_rate=(76.0, 0.15), kappa_gie=(190.0, 0.15), donadi_R0=5.4e-11)
#   plan: sodium cluster (uniform sphere, R 4 nm, 133 nm) E_G/hbar ~ 1.5e-11 /s; QGEM mass (1e-14 kg, R 1 um, 250 um) 76 /s; kappa < 190 kills GIE
