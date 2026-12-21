"""Test A pre-registration (plan ../plans/round_dec20_plan.md, section 'Version 2 after Fable critique').
Written BEFORE any run of a1_round.py / a2_carry.py / a3_budget.py (timestamp in results/thresholds_written.txt).
What I had seen when writing this: the plan, the critique scratch outputs (sim_dec20_critique/clock.py, clock2.py, arith.py) and
a_arith.txt.  'plan' = number stated in plan V2 or produced by the critique scratch; 'mine' = my own expectation, stated with its reason.

Dropped per V2: A1 (integer hop delay; the walk has no delay counter), A4 (bound-state spectrum), static mass-precision bounds.
"""
import math

# ---------------------------------------------------------------------------------------------- geometries
CRIT = dict(N=4096, g=2e-5, T=2000, sig=40.0, masses=(0.05, 0.0731))          # the critique's geometry (ring; the linear field has a seam at x = 0)
FREE = dict(N=32768, g=2e-5, T=2000, sig=40.0, masses=(0.05, 0.0731, 0.031, 0.11, 0.17))   # same field, ring 8x longer: seam 16384 cells away
BITS = tuple(range(8, 29))

# ---------------------------------------------------------------------------------------------- A-round (a1_round.py)
# plan V2: "rounded rule = cliff while step > packet then an envelope (eta 1.4e-4 at b = 14 -> 5.9e-8 at b = 28)"
ROUND_ETA_B14 = (1.4e-4, 0.25)        # plan: |eta(0.05, 0.0731)| at b = 14 in the critique geometry, +-25%
ROUND_ETA_B28 = (5.9e-8, 0.25)        # plan: same at b = 28
ROUND_CLIFF = 0.3                     # plan: |fall/exact - 1| >= 0.3 for every mass when the step 2^-b/(th0 g) >= 16 sigma (cliff)
ROUND_SMOOTH = 1e-2                   # plan: |fall/exact - 1| <= 1e-2 when the step <= 2 sigma
ROUND_FREE_FACTOR = 10.0              # plan: the envelope is physical: with the seam 8x farther |eta(0.05, 0.0731)| stays within x10 of the
#                                       critique-geometry value at every b in 16..28
ROUND_FREE_MINE = 0.1                 # mine (contradicts the line above): the b >= 18 envelope is a seam artefact (the spread packet, sigma(T) ~ 500,
#                                       reaches the jump of the field at the ring seam 2048 cells away); seam-free |eta| <= 0.1 x critique value for
#                                       every b in 18..28.  Reason: the mean force on a smooth packet from a staircase of period L is the exact force
#                                       up to a factor exp(-2 pi^2 sigma^2 / L^2).
# redshift staircase (rest packet, th0 = 0.6, quasi-energy from the phase of <psi(0)|psi(T)>, T = 64)
STAIR = dict(N=8192, th0=0.6, g=2e-5, b=9, T=64, sig_narrow=12.0, sig_wide=330.0)   # step = 2^-9/(0.6 x 2e-5) = 162.8 cells
STAIR_MATCH = 0.03                    # mine: narrow packet (sigma <= step/8): measured energy error = packet average of the rounding error within 3% of eps
STAIR_FLAT = 1e-3                     # mine: two heights on the same step: |redshift between them| <= 1e-3 eps (exact rule: the full redshift)
STAIR_WIDE = 1e-6                     # mine: wide packet (sigma >= 2 steps): |energy error| <= 1e-6 eps (averaged away)

# ---------------------------------------------------------------------------------------------- A-carry (a2_carry.py)
# plan V2: "carry rule loses overlap ~0.16 eps^2 T into |k| > pi/4 where f varies"
CARRY_COEF = (0.16, 0.25)             # plan: (1 - F)/(eps^2 T) for th0 0.05, g 2e-5, random accumulator phases, b = 12, T in 1000..8000, +-25%
CARRY_HIK = 0.9                       # plan: at least 0.9 of the lost overlap sits at |k| > pi/4
CARRY_EPS2 = (1.9, 2.1)               # plan: 1 - F ~ eps^2: log2 slope of (1 - F) against -b between b = 6 and 14 at T = 2000
CARRY_PHI = 0.15                      # mine: uniform angle, random phases: (1 - F)/(eps^2 T) = phi (1 - phi) within 15% at T = 8000, phi = fractional
#                                       part of theta/eps in {0.1, 0.25, 0.5, 0.8}.  Reason: golden rule with a spatially white dither whose variance per
#                                       tick is eps^2 phi (1 - phi) and a flat density of final states (0.16 = 0.8 x 0.2 in the critique's case).
CARRY_UNISON = 10.0                   # mine: uniform angle, all accumulators in phase: 1 - F <= 10 eps^2 at every T (no growth: no spatial structure)
CARRY_SMOOTH = dict(g_small=2e-8, max_ratio=0.05, g_big=2e-5, band=(0.8, 1.25))
#                                       mine: accumulators started at zero in a gradient g: loss(g)/loss(random phases) <= 0.05 at g = 2e-8 (neighbouring
#                                       cells still tick in step after T = 4000) and within 0.8..1.25 at g = 2e-5 ("where f varies")
CARRY_HEAT = (0.05, 0.5)              # mine: energy gain per tick = h eps^2 with h in this range (lost share x final-state energy of order 1 rad/tick)
CARRY_ETA_FLOOR = 1e-12               # plan (A3, first version): carry rule gives eta at the floating-point floor.  NOTE: the critique scratch already
#                                       shows ~0.2 x 2^-b with random phases, so I expect this to FAIL; registered as the plan stated it.
CARRY_ETA_MINE = (0.02, 2.0)          # mine: carry, random phases, critique geometry: |eta(0.05, 0.0731)| / 2^-b in this range for b = 16..28
#                                       (first order in eps: the random start phases are a random static angle error eps/T per cell)

# ---------------------------------------------------------------------------------------------- A-budget (a3_budget.py): bits of a radian
BITS_JILA = (159.3, 133.7, 0.2)       # plan: rounded rule, Sr optical transition angle 1.45e-28 /tick resolved to 7.6e-21: b > 159 (Planck tick), 134 (cell 8e-28 m)
BITS_MICROSCOPE = (123.5, 0.5)        # plan: rounded rule, nucleon angle, step spacing below a 1 cm body at 710 km: b > 124
BITS_CARRY_COH = (74.0, 1.0)          # plan: carry loss, 70 s coherence, with the MEASURED coefficient: b > 74 +- 1
BITS_CARRY_HEAT = (149.0, 1.5)        # plan: carry loss, Earth heat 47 TW, with the MEASURED heating coefficient: b > 149 +- 1.5
BITS_U_CLOCK = (66.8, 0.2)            # plan: U register, resolution 7.6e-21 of range 1
BITS_U_NUCLEON = (202.0, 1.0)         # plan: one nucleon at the Earth's radius contributes U = 2.0e-61 -> 202 bits without carry

# ---------------------------------------------------------------------------------------------- POST-HOC block 1 (after the first run of a1_round.py,
# kept in results/a1_round_firstrun.txt; written before a1_round.py section (3) was run)
# First run: the envelope is identical with the seam 8x farther (ratio 1.00), so my seam-artefact expectation failed, and the wide packet did not
# average the staircase away (1e-3 eps, not 1e-6).  New reading to test: once the step is shorter than a cell the rounding error is a frozen
# pseudo-random angle error per cell, uniform in +-eps/2 (rms eps/sqrt(12)); the cell lattice aliases the staircase, so a packet averages it only
# as 1/sqrt(number of cells), not exponentially.  Force error on a rest packet = sum_j rho'(x_j) dtheta_j, so
#     rms(fall/exact - 1) = K (eps/sqrt(12)) sqrt(sum_j rho'_j^2) / (th0 g),   sum_j rho'_j^2 = 1/(4 sqrt(pi) sigma^3) for a Gaussian of density std sigma.
NOISE = dict(N=8192, g=2e-5, T=1000, masses=(0.6, 0.7, 0.8, 0.9), sigmas=(20.0, 40.0, 80.0), bits=(19, 20, 21, 22, 23, 24, 25, 26), seeds=(1, 2, 3, 4, 5, 6, 7, 8))
NOISE_K = (0.3, 3.0)                  # mine: K (rms over masses and bits at each sigma) within this range, for the rounding rule
NOISE_SLOPE = (-2.0, -1.0)            # mine: log-log slope of rms(fall/exact - 1) x th0 g / eps against sigma (expected -1.5)
NOISE_WHITE = (0.5, 2.0)              # mine: the same runs with the rounding error replaced by an explicit white uniform +-eps/2 angle error per cell
#                                       give an rms within this factor of the rounding rule's
