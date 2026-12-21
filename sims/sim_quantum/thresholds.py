"""Pass/fail thresholds.  Fixed BEFORE any engine or reference output was looked at
(written 2026-12-12, first file of the project).  Do not tune these to results.

Comparison is always engine vs the independent state-vector reference (reference.py),
never engine vs engine.
"""

# Exact enumeration (engine branches over every resolution outcome, product of the
# engine's own conditional probabilities) vs reference probabilities.
EXACT_TOL = 1e-9          # max |P_engine(o) - P_ref(o)| over all outcomes o

# Sampling: every outcome frequency f_o from N engine runs must satisfy
#   |f_o - p_o| <= SAMPLE_Z * sqrt(p_o (1 - p_o) / N)        (p_o from the reference)
# and an outcome with p_o == 0 must never occur.
SAMPLE_Z = 4.0

# CHSH / Mermin from samples: |S - S_ref| <= SAMPLE_Z * sigma_S (sigma from the samples).
# A Bell test "violates" only if S - SAMPLE_Z*sigma_S > 2 (CHSH) or M - 4 sigma > 2 (Mermin).

# No-signalling, sampled: chi-square homogeneity test of Bob's full outcome table across
# Alice's conditions; pass if p-value >= NOSIG_P.  Exact: max |dP_Bob| <= EXACT_TOL.
NOSIG_P = 1e-4

# An ablation (or an expected-failure test such as HOM with distinguishable packets)
# counts as "FAILS (as predicted)" if its exact distribution deviates from the reference
# by at least ABLATION_FAIL in some outcome probability, or CHSH S <= 2, or Mermin M <= 2,
# or Bob's exact marginal shifts by at least ABLATION_FAIL with Alice's choice.
ABLATION_FAIL = 0.05

# Amplitude pruning tolerance inside the engine (revision 3).
PRUNE = 1e-12
