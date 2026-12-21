# Plan H: conflict C1 - regime G burn noise through the undamped ten-tally wave layer

From /home/claude/review_final/REVIEW.md (conflict C1, rated high): the regime-G burn record is white,
non-conserved noise feeding wave tallies that may not be damped, and field energy now gravitates. No run has
fed the burn record through the wave rule; all noise analyses used an instantaneous Newtonian potential.
The reviewer's scalar stand-in estimate (/home/claude/review_final/check_noise_radiation.py) gives radiated
wave energy of 7.5e16 to 4e44 times the critical density over 13.8 Gyr everywhere in the surviving window.
The one 3D inheritance run used damping 0.02/tick (sim_edge2/itemA/kuhn3d.py).

## Test
1. Pre-register the reviewer's estimate (energy injection rate per unit volume as a function of R0, lambda,
   matter density) before running.
2. Feed a random burn record (regime G statistics, blurred over R0) into the undamped ten-tally wave layer
   (checks4 lattice code with the adopted field-energy/stress source) in a box with absorbing outer boundary;
   measure the radiated tally-wave energy flux and its scaling with burn rate, R0 and box size. Check whether
   the conservation constraints force cancellation (only the non-conserved part radiates; does a conserved
   source radiate only quadrupole at a much lower rate?).
3. Compare with the estimate; extrapolate to the universe (energy density vs critical density over 13.8 Gyr).
4. If it is fatal, test repairs: (a) time-averaged record (reviewer's range 1.4e-6 s to 0.6 s); (b) a
   conserved-current record (burns move T rather than create/destroy it, so the source obeys continuity);
   (c) record feeds only the instantaneous scalar part, not wave tallies. For each repair recheck the Plan D
   no-signalling bound (sim_burns) and the regime-G window.

## Version 2 after Fable critique (overrides above)
Framing (checked): the record M_hat = m0(dN/dt - b)/s1 (sim_burns/window.py) is scalar, floor-subtracted, T00 only;
the ten tallies are decoupled linear wave equations (checks4/p3_lattice.c), so only hb00 is driven and the
reviewer's estimate is the model at linear order. A homogeneous white field radiates at k ~ 1/R0 with no
multipole suppression; conservation fixes only longitudinal stress, so tensor radiation ranges from zero
(isotropic breathing burns) to the scalar rate.

1. Periodic spectral box (64^3, ten fields), not the lattice with absorbers.
2. Pre-register rate independent of matter density (regime G noise is occupancy-blind).
3. Four sources: (i) T00-only; (ii) conserved with white M_ij; (iii) conserved breathing (M_ij = delta_ij m);
   (iv) time-averaged record (tau).
4. Report energy two ways: sum of ten positive tally energies; GR-like form with link tallies negative.
5. Repair (b) conserved current must satisfy all four conservation laws with stated stress; derive the changed
   Kraus operators before rechecking the no-signalling window (don't just reuse the Plan D inequality).
6. Drop repair (c) (instantaneous scalar part is a faster-than-light channel).
7. Detector-band criterion: stochastic GW background Omega(f) vs LIGO/Virgo/KAGRA bound at ~25 Hz (look up the
   published O3 isotropic bound) and pulsar-timing bands; time-averaging leaves an f^3 spectrum below 1/tau.
Pre-registered expectations (critic): T00-only du/dt = (1.00 +/- 0.03) x 2 pi G c^2 S n_k, tensor share <1e-10,
constraint residual ~ sqrt(t) - C1 confirmed at face value; white M_ij tensor rate within 10x of scalar;
breathing: constraint <1e-13, tensor energy <1e-10 of scalar case; time-averaged: rate falls as n_k ratio.
Critic's estimates (unverified): at R0 = 4.2e-5 m, lambda = 1.8e-26 /s energy ~7.5e28 critical; Omega(25 Hz)
~2e-3 vs LIGO ~1e-9 (recalled), needing R0^3 lambda > ~1e-32 m^3/s or tau > ~0.1 s. Only survivor candidate:
breathing-conserved burns with GR-like energy. Verify all of this.

## General
Pre-register thresholds; new work in /home/claude/sim_c1/; don't break existing code; 2 cores, 7 GB;
under ~50 min compute.
