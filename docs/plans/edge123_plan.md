# Plan E: edge-case tests 1-3 (from Fable's edge-case design; its quick checks are in /home/claude/checks7/)

## Author decisions going in
- Photons must burn T. A photon is a minimal unit of transmitted information; it always hops on the next
  available tick of its cell (one tick per cell), unless it collides with something arriving in the inbox
  first or the cell is out of T. Its T cost scales with its energy. Light therefore sources gravity.
- Test 1 is expected to need a rule change: gravity's own stress must feed the shape tallies.

## Test 1: self-gravitating binary as a gravitational-wave source
- Rerun the ten-tally lattice (checks4/p3_lattice.c) with an orbiting pair held together by gravity, where
  the shape tallies are fed only by what matter carries. Expect (per checks7) about half the quadrupole
  amplitude and large non-tensor content.
- Fix: add the field's own stress to the tally source, computed locally from neighbouring tallies (Newtonian
  limit: -(1/4 pi G)(d_i phi d_j phi - 1/2 delta_ij |grad phi|^2), i.e. a Landau-Lifshitz-type term), so the
  total source is conserved. Rerun.
- Pass: far-field amplitude within 3% of the quadrupole formula; non-tensor share under 3%; constraints hold.
- Data: double-pulsar orbital decay vs GR 0.999963(63); GW170817 tensor-only preference.

## Test 2: light and the burn record
- Extend sim_burns: photons burn T on every hop at a cost proportional to energy (author's rule). Compare
  three variants: no photon burns (current), mean-share sourcing, burns proportional to energy with informative
  burns at the regime-P rate and at the regime-G (vacuum floor) rate.
- Check: light sources gravity correctly (active gravitational mass = E/c^2); no signalling (Bob's statistics
  shift under 1e-9); fraction of keV photons from z ~ 6 that get an informative kick, and the resulting
  angular blur vs sub-arcsecond X-ray images of z > 6 quasars (look up a real example and its resolution).
- Pass: one variant satisfies all three; report whether regime P or G survives and the allowed range.

## Test 3: uniform universe plus one lump
- Radial (or 1D chain) run combining the tally-wave gravity with growth by creation: uniform dust plus a
  1e-3 density lump. Earlier growth runs switched the background pull off by hand; find a rule that does
  this (or show none is needed), e.g. tallies measured relative to the local mean, or creation absorbing the
  homogeneous mode.
- Pass: pulse stretching (redshift) within 1% of the creation-only values (no double counting); lump growth
  within 5% of standard LCDM linear growth over the run. Data: supernova time-dilation exponent
  1.003 +/- 0.005 +/- 0.010; growth-rate surveys ~10%.

## Version 2 after Fable critique (overrides the above where they conflict; critique checks in /home/claude/checks8/)
Run order: (0) regression of beta, (1) photon timing exclusion map, (2) Test 1, (3) Test 3, (4) Test 2 engine work.

0. Regression first: adding field stress to the shape tallies may add about 1/2 U^2 to g00 and drop beta to ~0.75
   (estimate). Rerun checks4 p1a/p1b with the field-stress term; report beta and gamma.
1. Photon timing exclusion map (analysis): delay roughly D theta^2 / 6c from random kicks of size hbar/R0
   (order of magnitude). Use GRB 090510 (z = 0.903, sub-second structure, https://arxiv.org/abs/0908.1832);
   add CMB spectral distortion from injected kick energy (look up FIRAS limits) and chromatic delay if waiting
   for T depends on energy (dv/c < 4e-18 at 31 GeV). Deliver an (R0, s1) exclusion map for regimes P and G,
   combined with the Plan D window.
2. Test 1, corrected:
   - Field-stress term has a PLUS sign: +(1/4 pi G)(d_i phi d_j phi - 1/2 delta_ij |grad phi|^2).
   - Split: near zone (box about 4d) measuring the integrated (T + t)^ij and the conservation residual with
     matter moved by the lattice force; far field by retarded integral (extend binary_src.py) or the l = 2
     radial wave equation.
   - Lumps with W/d <= 0.06, or include lump internal stress.
   - Pre-registered ablations: matter-only gives 0.50; wrong sign gives ~0; rigid lumps give 1 - 3W^2/d^2.
     Give a numeric conservation-residual threshold. Optionally three orbital speeds extrapolated in v^2.
   - Scope note: this checks the source at ~3%; orbital back-reaction (pulsar decay) is not tested.
3. Test 3, corrected:
   - Radial shells (not a 1D chain), as a check of the field equations.
   - First-order transport for waves (second-order runs away under creation). State what a newborn cell
     inherits (T level, tallies).
   - Background rule: source = rho - rho_sched(t), tied to the birth schedule (not a local-mean window).
   - Runs: uniform only (tally bounded; stretch exponent within 0.005 of 1); matter-only lump over x10 in a,
     fitting both modes. Pre-registered: growth ~ a^1 correct; a^1.5 double-counted; a^-1.5 density-driven
     creation alone. Optional compensated top-hat (exterior unperturbed).
4. Test 2 engine work:
   - Separate deterministic T cost (every hop, proportional to energy; matter proportional to gamma m) from
     recorded informative burns (probability p = s E << 1 per hop).
   - Add photon energy and direction as real attributes; R0-blurred amplitude update; kick = hbar/R0 that
     actually deflects; handle bosonic photons (remove/replace the boson assert properly).
   - Photons must feed the link and shape tallies (a beam's pull on a static body is 4GEm/bc^3; parallel
     beams attract zero), not just "active mass E/c^2".
   - Respecify the interference test: fringes must drop by the predicted back-action.
   - No-signalling with the mean-share ablation alongside.

## General
Fix thresholds before running; rerun relevant existing suites if code is shared. 2 CPU cores, C for hot loops.
Deliverables: code in /home/claude/sim_edge/, plots in plots/, report in the reply.
