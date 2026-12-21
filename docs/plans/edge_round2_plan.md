# Plan F: edge tests 4, 6, 7, 10 plus the open inheritance rule

Context: see /home/claude/plans/edge123_plan.md and the results in /home/claude/sim_edge/ (thresholds.py, logs).
Rule changes now adopted: (1) field energy+stress feed all ten tallies; (2) regime G informative burns
(vacuum floor) for matter and light; (3) sink = density minus birth schedule, currents shared among new
parallel links, tally thins as 1/a; (4) matter internal stress feeds shape tallies.
Edge-test designs: /home/claude/checks7/ (Fable's ranked list).

## Item A: cell-level inheritance rule (open from Test 3)
Find a local rule for what a newborn cell inherits (T level, link currents, tallies) that makes the tally
thin as 1/a (tally exponent = current exponent - 1) at cell level, and check a bound body's field does not
drift (target: below the lunar-ranging bound, ~7.6e-14 per year as quoted in sim_growth; verify the source).
Pre-register the failing variants from Test 3 (copy-everything -1.50; shared-current + copied tally 1.63).

## Item B (edge test 4): dispersion on the crystal mesh
Speed vs wavelength and direction for the light, tally and matter rules on the labelled-bisection crystal
mesh (sim_timeslice). Pass: dc/c falls as (cell/lambda)^2 or faster, with one limiting speed for all three
rules. Convert any linear term to a bound on cell size using LHAASO GRB 221009A limits
(https://arxiv.org/abs/2402.06009v3).

## Item C (edge test 6): one clock-rate curve for three strong-field numbers
Vary f(tally) beyond second order (must keep beta = 1); fit black-hole shadow, innermost stable orbit
frequency and ringdown frequency and damping together. Data: EHT Sgr A* (-0.08 +/- 0.09 deviation, in the
workspace), GW250114 ringdown (https://arxiv.org/pdf/2509.08099v1). Note tick ~ f and hop ~ f^2 force
g_tt * g_rr = -1; say whether one f can fit all three and, if not, which rule must change.

## Item D (edge test 7): gravity-mediated entanglement
Two superposed masses coupled only through burn records (regime G). Expect negativity 0 (to 1e-9) and
compute the predicted visibility loss for a realistic proposal (e.g. 1e-14 kg, 2.5 s). This is the model's
headline prediction.

## Item E (edge test 10): entangled partner swallowed by a frozen core
Board entries clear only when every copy checks in; frozen cells never tick. Check outside statistics stay
unchanged (Bob's shift under 1e-9) and open questions per swallowed packet stay bounded; propose a rule if not
(e.g. frozen cells still read the board, or the core settles questions on entry).

## Version 2 after Fable critique (overrides the above where they conflict). Order: A, D, C, B, E.

A (inheritance), build with changes:
- Threshold: lunar ranging 2021, dG/G = (-5.0 +/- 9.6)e-15 /yr (https://arxiv.org/abs/2012.12032); use
  |d ln G / d ln a| <= 3.5e-4 (2 sigma, H0 = 6.9e-11 /yr). Run two growth rates 4x apart; report how drift
  scales with H. Second criterion: accumulated tally-vs-current mismatch since a body formed (redshift tests
  allow ~2.5e-5, recalled - verify if possible).
- Cause: (nu, j, D) is first-order wave form and j + grad D is conserved, so inheritance mismatch is remembered.
- Candidates: (a) each link current relaxes locally to the tally difference across it (errors leave at c);
  (b) fixed 2^(-1/3) per bisection (exact by construction; label it as such); (c) diffusive smoothing as a
  trap (must show relaxation time grows as r^2 vs required ~r).
- Minimal: radial chain with discrete births, then 3D Kuhn levels 9->15 for the survivor; rerun Test 3.

D (gravity-mediated entanglement), build with changes:
- Add the missing coupling: a packet's phase advances at the clock rate set by the record-fed tally. Run both
  "mass feels its own record" and "does not".
- Negativity 0 is a theorem here, so treat it as a code check, computed on the record-averaged state. Add a
  direct-coupling ablation reproducing the Bose et al. phases 0.44 and -0.13 rad (https://arxiv.org/pdf/1707.06050.pdf).
- Headline: single-mass visibility loss for that proposal, minimised over the surviving regime-G (R0, lambda)
  window. Critic's rough estimate: below 0.03 everywhere (unverified) - compute it.

C (strong field), build with changes:
- Not a fit. Pre-register zero-parameter numbers: shadow +4.6% (1.4 sigma from EHT Sgr A*), ring frequency and
  damping -4.4%, ISCO -6.9%; give the c3 interval allowed.
- Compute l = 2 quasinormal modes of the model's own wave operator (first reproduce Schwarzschild
  0.3737 - 0.0890i). Take GW250114 intervals from the paper body (https://arxiv.org/abs/2509.08099v1).
  State that the remnant spins and the model has no rotating solution yet. Note g_rr's U^2 term is 2 vs GR's 3/2.

B (dispersion), rethink -> structural version:
- Light: time-reversible scattering makes omega^2 even in k and cubic symmetry makes the k^2 term isotropic, so
  it cannot fail; state this and give the LHAASO bound on cell size (<~ 2.7e-28 m / sqrt(coefficient)).
- Define tally (link and shape) transport on the mesh, then do an exact Bloch analysis of the unit cell
  (levels mod 3). Real failure mode: rank-4 anisotropy for link/shape tallies - speed depending on direction or
  polarisation at any cell size. Pass: one isotropic k^2 form for all rules to 1e-10.
- Optional: clock-comparison anisotropy limits may bound cell size harder than LHAASO.

E (frozen core), rethink:
- Current engine applies entries globally with no per-cell ticks; "frozen" in checks3 means ticking <10%.
  Implement per-cell board reads for this test and compare two rules: (i) condition at posting (entries
  clear at once, frozen copies updated lazily but statistics fixed at posting); (ii) settle on entry into the
  core (state the basis). One test: an interferometer arm frozen then released; fringes and Bob's statistics
  under each rule; open-question count.

Keep meshes <= 5e6 tetrahedra. Total about 40 min of compute plus reruns.

## General
Pre-register thresholds and ablation values; don't break existing code (new work in /home/claude/sim_edge2/);
2 cores, 7 GB, C for hot loops; under ~75 min compute.
