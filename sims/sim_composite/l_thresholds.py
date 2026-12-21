"""Pre-registered expectations and limits for Plan L (plans/composite_plan.md, "Version 2 after Fable critique").

Written 2026-12-15 BEFORE any script in this folder produced a fall ratio R (results/thresholds_written.txt holds the time).
Seen beforehand: the critique scratch (critique_scratch/chk.py, run2_boxcheck.txt) and a code sanity run of l_pair.py
(unitarity 4e-16; free-walker a/g at m = 0.1: coin 0.99679, A 0.91941, S 0.91979; coin-world E_b/2m = 0.95772 at f = 1,
m = 0.1, phi = 0.6, equal to the scratch).  No world-S pair result and no new R had been seen.
Do not tune these to results.  Anything decided after seeing output is marked POST-HOC where it is used.
"plan" = registered in the plan; "mine" = derived by hand here before running; "scratch" = critique scratch value.

Quantities (band derivatives at K = 0, uniform f = f0 = exp(-U_off)):
  E_b        bound pair's energy per tick;  beta = 1 - E_b / (2 E_free)      inertia = 1 / (d2E_b/dK2)
  weight     dE_b / dln f                    s = -dln E_b / dln phi at the operating point
  R          (weight x d2E/dK2) of the pair / the same of one free walker of mass m in the same world  (= a_pair / a_free)
  Lorentz    inertia x c^2 / E_b, c = 1 (coin world) or f0^2 (worlds A, S): 1 for a valid bound state
Worlds and bonds: see l_pair.py.  'coin' is primary.  World S is my construction of the plan's "stay-amplitude hop that
keeps the mover label": a go/wait flag per mover, go amplitude f.  (A strictly local unitary hop of one register can only
shift by whole cells, so a slower mover that keeps its label needs one extra internal state; its partner band sits at
quasi-energy pi.)
"""
import math

U_OFF = 0.02
MASSES = (0.2, 0.1, 0.05)                 # plan
MASS_EXTRA = 0.025                        # mine: one more halving, for the residual exponent (variants listed below)
BOX = {0.2: 128, 0.1: 256, 0.05: 512, 0.025: 1024}   # M (worlds coin, A: r = -M..M in steps of 2) and L (world S: r = -L..L)
BOX_MIN_LENGTHS = 7.0                     # plan: half-width >= 7 decay lengths, lambda = c / sqrt(theta^2 - (E_b/2)^2)
PHI = {'coin': (0.6, 0.9), 'A': (0.6, 0.9), 'S-cross': (0.6, 0.9), 'S-tick': (1.2, 1.8), 'K4': (0.6,)}
# continuum (massive Thirring-type contact, phase phi per crossing): E_b = 2 m f cos(phi/2), binding 4.5% and 10.0%;
# s = (phi/2) tan(phi/2) = 0.0928, 0.2174.  World S per tick: Born phase per crossing = Phi / (2 f^2), hence phi doubled there.
DL, H_OVER_M = 1e-3, 0.05                 # steps in ln f and ln phi; K steps h = 0.05 m and 2 h (Richardson)

# ============================================================================ L1  gravity off (f = 1; coin world = world A there)
L1_OPP_M01 = {0.6: 3e-3, 0.9: 6e-3}       # plan (phi 0.6; scratch 1.6e-3); mine (phi 0.9): |inertia/energy - 1| at m = 0.1
L1_SHRINKS = True                         # plan: |inertia/energy - 1| strictly smaller at each halving of m; exponent reported
L1_K4_MIN = 0.03                          # plan: K4's bond (all four mover pairs) must fail: |inertia/energy - 1| >= 0.03 at every m
L1_K4_STAYS = 0.5                         # mine: and it does not go away: value at m = 0.025 >= 0.5 x value at m = 0.2
L1_CONTINUUM = 0.004                      # mine: |E_b/2m - cos(phi/2)| at m = 0.05 (phi = 0.6: scratch extrapolates to 0.0012)

# ============================================================================ L2  coin world, U_off = 0.02
L2_R0_MAX = {0.2: 8e-3, 0.1: 6e-3, 0.05: 4e-3, 0.025: 3e-3}   # plan: n = 0 universal, |R - 1| (scratch 1.006, 1.0045); and decreasing
L2_R1_TOL, L2_R2_TOL = 0.01, 0.015        # plan: |R_1 - (1 - s)|, |R_2 - (1 - 2 s)|, s at the operating point (scratch 0.929/0.922, 0.858/0.846)
L2_IDENTITY = 1e-6                        # mine: weight_n(phi) = weight_0(phi f0^n) - n s E_b exactly on the lattice (relative; code check, cannot fail)
L2_SCRATCH = {(0.2, 0): 1.00615, (0.1, 0): 1.00452, (0.2, 1): 0.92916, (0.1, 1): 0.92214, (0.2, 2): 0.85792, (0.1, 2): 0.84613}
L2_SCRATCH_TOL = 1e-3                     # the scratch's single-step K difference is biased by <= 5e-4

# ============================================================================ L3  world A (staggered coin, hop f^2), contact on the R/L labels
L3_SCRATCH_R1 = {0.2: 1.049, 0.1: 1.013, 0.05: 0.950}          # plan; phi = 0.6
L3_SCRATCH_TOL = 2e-3
L3_WORKS = 5e-3                           # a power n "works" if |R_n - 1| <= 5e-3 at m = 0.05 AND 0.025.  plan/mine: none of n = 0, 1, 2 does
L3_NSTAR_DRIFT = 0.5                      # mine: the power that would give R = 1 (linear interpolation) moves by >= 0.5 from m = 0.2 to 0.05
L3_NO_CONVERGENCE = 0.03                  # mine: |R_1(m = 0.025) - R_1(m = 0.05)| >= 0.03 (the misfit grows as m falls)

# ============================================================================ L4  world S (go/wait flag, mover label kept)
L4_FREE = {0.2: 0.02, 0.05: 2e-3}         # mine: |a_free / (g f0^4) - 1|  (m = 0.1 seen in the sanity run: 0.9964)
L4_LORENTZ_M01 = 0.01                     # mine: |inertia f0^4 / E_b - 1| at m = 0.1, both rules at their candidate n; decreasing with m
# 'cross' (phase phi per crossing, not slowed: n = 0).  mine: every path through a crossing collects exactly phi whatever f is,
#    so the coupling is f-independent and the pair is universal: R -> 1.
L4_CROSS_R0 = {0.1: 0.01, 0.025: 5e-3}    # mine: |R - 1|, and decreasing with m
L4_CROSS_R1_TOL = 0.015                   # mine: slowed by f: |R_1 - (1 - s)|
# 'tick' (same cell, per tick, Phi = phi f^n).  plan: n = 2 universal.  Same criterion as 'cross':
L4_TICK_R2 = {0.1: 0.01, 0.025: 5e-3}     # plan: |R_2 - 1|, decreasing with m
#    mine: n = 2 holds at Born level only (coupling / c = Phi / f^2).  Beyond Born the number of ticks two opposite movers share
#    a cell is spread (they can also swap across a link and never meet), and that spread depends on f.  I expect the plan's
#    criterion to FAIL: R_2 tends to a constant away from 1, and the best power depends on the binding strength:
L4_TICK_MINE_FAILS = True
L4_TICK_NSTAR_SPLIT = 0.05                # mine: |n*(phi = 1.2) - n*(phi = 1.8)| >= 0.05 at m = 0.05
L4_TICK_SLOPES = 0.15                     # identity-level: (R_1 - R_2) / s and (R_0 - R_2) / (2 s) = 1 within 15%
# weaker field, U_off = 0.002, m = 0.1 and 0.05:
L4_WEAK_U = 0.002
L4_WEAK_CROSS = 0.01                      # mine: 'cross' n = 0 still |R - 1| <= 0.01
L4_WEAK_TICK_SHIFT = 0.01                 # mine: 'tick' n = 2: R differs from its U_off = 0.02 value by >= 0.01 (rule depends on field strength)
# Verdict rule: a world-S bond "fixes" world A's problem if it passes its R criterion at both phi and the Lorentz check.

# ============================================================================ L5  one wave run (coin world, opposite-mover bond)
L5 = dict(N=512, T=1000, g=2e-5, m=0.2, phi=0.6, sigma_X=40.0, M_rel=128, window=100, every=20, powers=(0, 1))
L5_TOL = 3e-3                             # mine: |a_wave / a_band - 1|, a_band = g <weight(K) E''(K)> over the packet's K (K4 coin world: 4e-4 to 5e-4)
L5_BOUND_MIN, L5_NORM_MAX = 0.99, 1e-10

# ============================================================================ L6  Eotvos-style difference and bounds
# eta_sim = R(stronger bond) - R(weaker bond), same m and rule; slope = eta_sim / (beta_strong - beta_weak)
L6_UNIVERSAL_ETA = 3e-3                   # mine: coin n = 0 and S-cross n = 0: |eta_sim| <= 3e-3 at m = 0.05, decreasing with m
L6_SLOPE = {1: -2.0, 2: -4.0}             # plan (s ~ 2 x binding fraction): coin world slope -2 n within 25%
L6_SLOPE_TOL = 0.25
MICROSCOPE = dict(eta=-1.5e-15, stat=2.3e-15, syst=1.5e-15, ref='arXiv:2209.15487 (as given in the plan; not looked up again)')
TI_PT_BINDING_DIFF = 8.5e-4               # plan (recalled): difference of nuclear binding fractions, Ti vs Pt
# per unit binding fraction the bound is ~ sqrt(2.3^2 + 1.5^2) e-15 / 8.5e-4 = 3.2e-12; a simulation good to 1e-3 can only
# confirm a rule through the exact identity plus the scaling of the lattice residual with m.
