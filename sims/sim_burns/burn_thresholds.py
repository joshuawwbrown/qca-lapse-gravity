"""Pass/fail thresholds for the burn rule (Plan D).  Written 2026-12-13 BEFORE any burn engine,
reference or window output existed.  Do not tune these to results.

The sim_quantum thresholds are reused unchanged (imported, not copied):
  EXACT_TOL = 1e-9   exact enumeration vs independent reference, max |dP| per outcome
  SAMPLE_Z  = 4.0    sampled frequency vs reference probability, per outcome
  NOSIG_P   = 1e-4   chi-square homogeneity p-value for sampled no-signalling
  ABLATION_FAIL = 0.05   an ablation "FAILS (as predicted)" only if it deviates by >= this
"""
import _paths  # noqa: F401
from thresholds import EXACT_TOL, SAMPLE_Z, NOSIG_P, ABLATION_FAIL  # noqa: F401

# ---- B1 no-signalling through gravity (Bob's burn record / meter vs what Alice does)
# exact: total-variation distance between Bob's FULL record distributions for any two of
# Alice's conditions <= NOSIG_TV_EXACT, and every one of them within EXACT_TOL (max |dP|) of the
# independent reference (burn_reference.py).
NOSIG_TV_EXACT = 1e-9
# sampled: chi-square homogeneity over the binned finite-resolution meter reading across
# Alice's conditions, p >= NOSIG_P; raw footprint click-count frequencies within SAMPLE_Z of
# the reference in every condition.
# ablation (burns drawn from the funded share, NO amplitude-table update): must show
#   exact TV(settled, never) >= ABLATION_FAIL  and  sampled chi-square p < NOSIG_P
# at the same N as the passing rule.  Otherwise the row reads "does NOT fail".

# ---- B2 interference vs burn back-action
# exact: |V_engine - V_ref| <= EXACT_TOL with V_ref = product of per-draw Bhattacharyya
# coefficients (reference), joint (record, detector) distribution maxdiff <= EXACT_TOL,
# and the trade-off identity V = BC(P(record|branch U), P(record|branch L)) computed from the
# engine's own definite-branch records, |V - BC| <= EXACT_TOL.
# duality: D^2 + V^2 <= 1 + DUALITY_TOL (D = TV distance between the two definite-branch record
# distributions, i.e. the best any meter can do).
DUALITY_TOL = 1e-9
# sampled long holds: P(DE) within SAMPLE_Z of reference at every phase; finite-resolution
# meter distinguishability D_meter (sampled, with its 4-sigma error) must not exceed
# sqrt(1 - V_ref^2).
# ablation (no update): V stays 1 while the meter still tells the branches apart, so the row
# "FAILS (as predicted)" if D^2 + V^2 >= 1 + ABLATION_FAIL.

# ---- B3 massless photons unaffected
# (a) photon Mach-Zehnder inside a burning world with a massive bystander: exact fringe
#     maxdiff <= EXACT_TOL against sim_quantum/reference.py.
# (b) the whole sim_quantum suite run with BurnEngine substituted for Engine: every row's
#     verdict identical to the plain rerun, and the same count "as required" (82/83; the one
#     other row is the pre-existing 'marker resolves: visibility' ablation that cannot fail).

# ---- Part 1 numerics (window.py)
# trade-off: for every (b, s) tested the exact Bernoulli product Gamma * S_bar must be
# >= 1/8 (never below, tolerance 1e-12), and within TRADEOFF_CONT_TOL of 1/8 when s/b <= 0.01.
TRADEOFF_CONT_TOL = 0.02
# convention check: my CSL back-action force-noise formula applied to the LISA Pathfinder test
# mass must reproduce the published bound (Helou et al., lambda <= 2.96e-8 /s at r_C = 1e-7 m
# for S_a^(1/2) = 5.2 fm/s^2/rtHz) within this factor; otherwise the window numbers are not
# trustworthy and are reported as such.
CONVENTION_FACTOR = 2.0
# Monte-Carlo check of the gravity-noise integral (sphere self-field energy): within 2%.
MC_TOL = 0.02

# ---- sample sizes and seeds (fixed)
N_SIG = 50_000      # runs per condition, no-signalling and its ablation
N_VIS = 20_000      # runs per (hold time, phase)
N_METER = 20_000    # runs per definite branch for the meter distinguishability
SEED_BASE = 20261213

# Note added 09:2x UTC, still before any burn test was run: sampled frequency and chi-square
# checks over many-valued readings pool adjacent outcomes until the expected count is >= 10
# (z-test) or the pooled column total is >= 40 (chi-square).  Without pooling a single event in
# a 1e-7 tail gives z > 10 by itself.  Pooling rule fixed here, not chosen after seeing data.
POOL_MIN_EXPECTED = 10
POOL_MIN_COLUMN = 40
