"""Pre-registered expectations and limits for Plan K, minimal run K1-K5 (plans/outflow_plan.md, "Version 2 after
Fable critique").

Written 2026-12-15 BEFORE any script in this folder produced output (results/thresholds_written.txt holds the time).
The only numbers seen beforehand are those of the critique scratch (critique_scratch/chk.py, rerun unchanged today).
Do not tune these to results.  Anything decided after seeing output is marked POST-HOC where it is used.
"plan" = registered in the plan; "mine" = derived by hand here before running; "stored" = from an earlier log.
Units: cells and ticks (c = 1 at f = 1).  U = packet-carried running total, f = exp(-U), mass towards +x.

Reading of the plan used throughout
  signed     U += (current on the link crossed, in the direction of the hop) / c^2      [+ T0 - level per tick]
  rectified  as signed but only links along which T flows OUT of the cell being left count (hops against the flow add 0)
  current-read   the clock reads the local link current itself, not the running total
  per rotation   momentum gain = (phase rotated) x link current / c^2: once per rest rotation, twice per hop rotation.
                 Realised by the clock itself: coin angle m f plus rule A's hop amplitude f^2, H = f sqrt(m^2 + f^2 p^2).
"""
import math

# ============================================================================ K1: 1D walk, uniform gradient
K1 = dict(N=16384, T=4000, g=1e-6, sigma=200.0, x0=8192, U_off=0.02, masses=(0.05, 0.1, 0.2),
          k_over_m=(0.0, 0.3145), w_fixed=0.1, hop_weights=(1.0, 1000.0), every=8)
# U(x) = U_off + g (x - x0) >= 0 on the whole ring.  Fall = quadratic fit of the centroid, a = 2 x coefficient.
# "eikonal" = rays of the variant's own lattice H(x, k, t), bundled over the packet's actual momentum density.
K1_EIK_TOL = 1e-3            # plan: own-rotation tilt falls within 1e-3 of the eikonal, all masses and speeds
K1_HOP_MAX = 1e-3            # plan: per-hop tilt gives |a| <= 1e-3 g (a static link phase is a gauge); signed and rectified,
                             #       tilt per hop = W m g with W = 1 and 1000  (scratch: 1.0e-4 at W = 1000)
K1_FIXED_RATIO = (math.tan(0.2)/math.tan(0.05), 0.01)   # plan "fixed tilt ~ 1/E": a(m = 0.05) / a(m = 0.2) at rest = 4.051 within 1%
K1_DOUBLE = (2.0, 0.002)     # plan: clock plus a separate own-rotation tilt: a / a(clock alone) = 2.000 (at rest)
K1_RECT = (0.5, 0.005)       # plan: rectified running total: half-strength steering, a / a(signed) at rest
# mine: rule A at rest, eikonal a / (g f0^4) = (m f0)/tan(m f0)-like lattice factor: deviation from 1 is O(m^2/3); reported, not a test

# ============================================================================ K2: radial flow (a = GM/c^2 = 1, dr = 0.05, t = 120)
K2_IDENTITY_MAX = 1e-6       # mine: |link current x dr / c^2 - tally difference across the link|, faces r = 5..50 (stored sum error 8.4e-9)
K2_REDSHIFT = (0.83527, 1e-4)   # plan: signed, packet parked at 50 then hopped in to 5: exp(-(U5 - U50))
K2_ROUNDTRIP_SIGNED = 1e-6   # mine: signed, 50 -> 5 -> 50: |U - U50|
K2_ROUNDTRIP_RECT = (0.18, 1e-3)   # mine: rectified, 50 -> 5 -> 50: U - U50 = a/5 - a/50 (the way out adds nothing back)
K2_RECT_RATCHET = (0.05/25.0, 0.02)  # mine: rectified, one hop out and back across the face at r = 5 adds |J| dr = a dr / r^2 = 0.002 (2%)
K2_CURRENT_READ = (0.01, 0.05)     # plan "~ (cell / r) x GR ~ 1e-2": U_read(5) / (a/5) = dr / r = 0.0100 within 5%
K2_CURRENT_EXP = (-2.0, 0.02)      # plan: exponent of the current-read U against r, 5..50
K2_NOLEVEL_PARKED = 1e-12    # plan: without the level term, clocks parked since before the source show 0 redshift
K2_PARKED_LEVEL_TOL = 1e-4   # mine: with it, parked clocks in the cells just outside r = 5 and 50 show exp(-(1/r1 - 1/r2)) of their radii
K2_NOLEVEL_DISAGREE = (0.18, 1e-3)  # mine: without it, a clock carried in from 50 and one parked at 5 differ by U = 0.18 in the same cell

# ============================================================================ K3: rays (continuum limit of the hop rules), b = 1000 a, X = 1e6 a
#   variant: (hop speed, tilt weight)            bending x b / a     one-way delay / [a ln(4 X^2 / b^2)]
K3_RAYS = {'unslowed, weight E': (2.00, 0.00),   # plan
           'unslowed, weight 2E': (4.00, 0.00),  # plan
           'rule A (hop f^2)': (4.00, 2.00),     # plan (stored 4.0126, 2.0012)
           'clock on rotation only (hop f)': (2.00, 1.00)}   # mine (extra): H = f |P|
K3_TOL, K3_ZERO = 0.01, 0.01
K3_PERIHELION = (1.001, 0.001)   # plan: advance / (6 pi a / p), r_p = 3000 a, e = 0.3 (stored 1.0010)

# ============================================================================ K4: two-body composite (1D, contact phase phi per tick when x1 = x2)
K4 = dict(N=512, T=3000, g=2e-6, m=0.2, phi=0.6, sigma_X=40.0, U_off=0.02, M_rel=128, window=100, every=20)
# worlds: 'A' rule A (coin m f, hop f^2);  'coin' coin only (coin m f, hop unslowed).  Contact phase phi f^n, n = 0, 1, 2.
# R_n = a(composite) / a(free packet of mass m, eikonal at rest, same f0);  beta = binding energy / total energy of the pair.
K4_PLAN_R1 = (1.000, 0.01)       # plan: interaction phase scaled by f -> composite falls like a free packet (1% allows lattice terms)
K4_PLAN_EXCESS = (1.0, 0.25)     # plan: unscaled -> excess = binding fraction: (R_0 / R_1 - 1) / beta = 1 within 25%
# mine, derived before the run (non-relativistic, contact interaction; binding B = mu_eff lambda^2 / 2):
#   rule A:  kinetic term f^3 p^2 / 2m, so B ~ f^(2n - 3); universal needs B ~ f, i.e. n = 2 (the coupling rides on the hop
#            rate c = f^2, as a fixed fine-structure constant does); R_n = 1 + (4 - 2n) beta
#   coin:    B ~ (m f)(phi f^n)^2 = f^(1 + 2n); universal at n = 0; R_n = 1 - 2 n beta
# so with a contact phase the plan's two numbers are expected to FAIL in both worlds (R_1 = 1 + 2 beta or 1 - 2 beta;
# unscaled minus f-scaled = 2 beta, not beta, because B goes as phi^2).
K4_MINE = {'A': {2: 0.0, 1: 2.0, 0: 4.0}, 'coin': {0: 0.0, 1: -2.0, 2: -4.0}}   # (R_n / R_universal - 1) / beta
K4_MINE_TOL = 0.25               # relative, on the non-zero slopes (relativistic internal motion, v ~ phi / 2)
K4_UNIVERSAL = (1.00, 0.02)      # R at the universal n (lattice terms ~ m^2)
K4_EIK_TOL = 2e-3                # mine: wave fall / composite eikonal (bundled, from the exact two-body band E_b(K; f)) - 1
K4_BOUND_MIN, K4_NORM_MAX = 0.99, 1e-10

# ============================================================================ K5: branch-U mismatch (3D flow lattice, 96^3, c^2 = 0.25)
K5 = dict(N=96, c2=0.25, steps=120, split=80, ramp=40, pulse=0.5)
# One packet at A = centre + (8, 0, 0) splits at step 80; every branch ends in B = centre + (2, 6, 0) at step 120.
#   b1: 6 hops -x then 6 hops +y, then waits;   b2: +y first, then -x, then waits;   b3: waits 28 ticks, then as b1;
#   b4: as b1, then 5 hops further +y and 5 back, then waits.
# Mismatch = largest |U_i - U_j| at step 120, in units of |U gained by b1 under the signed rule|.
K5_SIGNED_MAX = 1e-10            # mine: signed + level: 0 (identity), steady and pulsing
K5_RECT_MIN = 0.5                # mine: rectified + level: b4 against b1 differs by the return leg, estimate 2.1 x; registered >= 0.5
K5_NOLEVEL_PULSE_MIN = 0.01      # mine: signed without the level term, pulsing source: b3 against b1 >= 0.01
K5_NOLEVEL_IDENTITY = 1e-10      # mine: that mismatch equals the level terms the branches missed while waiting (exact)
# stored consequence of a differing per-copy label: sim_sm/results/t4.txt "arm timers 3 and 4: visibility 0.000000000"
