# Plan G: edge tests 9, 5, 8 (remaining from /home/claude/checks7/ design)

Adopted rules so far (see /home/claude/sim_edge/, /home/claude/sim_edge2/, /home/claude/sim_edge3/):
field energy+stress feed all ten tallies; regime G informative burns; sink = density minus birth schedule;
matter internal stress feeds shape tallies; inheritance rule (a) (copy T and tally, share currents,
relax currents halfway to tally difference each tick); frozen-core rule (i) (condition and clear at
posting); tallies stored as ten numbers per cell in the crystal frame; photons burn T per hop proportional
to energy and hop on the next available tick.

## Item 9: photon bunching and fermions vs one packet per cell
Three-photon splitter (tritter) and Hong-Ou-Mandel with a cap of one packet per cell on and off; a fermion
pair at a beam splitter. Edge: bunching puts two photons in one cell; the burn engine rejects bosonic masses.
Standard: permanents (bosons) and determinants (fermions). Candidate rule: cells store occupation numbers
per mode (no packet IDs), so "one packet per cell" becomes "one mode-record per cell" with any boson count.
Pass: probabilities match permanent/determinant references to 1e-9; state what the cap does.

## Item 5: staggered births with light and a Bell pair
On a mesh with staggered cell births (per-cell phase clocks), propagate light and resting packets; run a
Bell pair with splits happening in Alice's arm only. Edge: copying amplitudes into new cells adds norm;
sharing conserves norm but scatters; lineage counts vary 1-30% by clock variant. Standard: photon number
conserved; no signalling. Pass: photon-to-matter ratio even to 1e-5 (CMB evenness ~1e-5, recalled - verify);
Bob's statistics shift under 1e-9. Use inheritance rule (a) analogues for amplitudes.

## Item 8: matter-wave interferometer in a T gradient with burns on
Motion, gravity and burns have never run together in the board engine. Standard phase: m g area / (hbar v)
(e.g. COW neutron experiment, atom interferometer gravimeters). Pass: phase within 1e-3 of standard; visibility
loss equal to the predicted burn back-action. Scale down from the 3 h estimate.

## Version 2 after Fable critique (overrides above; critique checks in /home/claude/checks9/). Order: 9, 5, 8.

Shared finding: in the frozen-cell engine, a cell skipping a tick merges two successive-tick copies of a photon
and Bob's 45-degree statistics go 0.5/0.5 -> 1/0 (checks9/pileup.py): per-cell clocks signal for packets longer
than one tick. Required rule: amplitudes move only by norm-preserving (unitary/isometric) local maps. Treat this
as a rule to establish and test in items 5 and 8.

Item 9 (with changes): keep Hong-Ou-Mandel as regression; add tritter (1/3 one-per-port; 2/9 each all-in-one-port;
0 for 2+1), a fermion mode (sorted labels with permutation sign), bosonic masses under burns. Define the cap and
pre-register: "delete and renormalise" gives coincidence 1 instead of 0.04 at T = 0.6 and zero norm at T = 0.5;
"hold back a tick" = the merge failure. Recommend: occupation-number cells (no cap on boson count per mode).
Optional: cap vs packet length w.

Item 5 (split):
 5a amplitudes: isometric birth rule - parents keep (a, -e), newborn gets (b, b), e = b^2/2a (exact to 1e-16);
    norm threshold 1e-12; ablations: copying (norm x1.5), positive sharing (loses 25-50% of alternating mode).
    Bell zero shift is a theorem for any isometry: code check plus copy ablation (Bob 2/3).
 5b evenness: region-count variation vs block size from sim_timeslice `grow` for clock variants A, B, C
    (no light). Threshold from isocurvature limits (Planck 2018 X, https://arxiv.org/abs/1807.06211) at
    0.002-0.1 per Mpc, not cell scale; report whether variation declines with block size. If not, try a
    phase-mixing clock rule. State the uncertainty about whether lineage regions are cosmological.

Item 8 (off the board engine): 1D gravimeter with the round-1 two-amplitude walk for motion (free fall
g*theta/tan(theta): use theta <= 0.055 or extrapolate); reference = lattice eikonal phase. Compare how tick
rate enters: (a) fractional gates, angle m*f (unitary); (b) whole ticks at rate f (merges at slips);
(c) random 0/1 funding (coherent share decays at eps(1-eps)theta^2 per tick; extrapolate to Rb-87 with Planck
ticks and compare to 70 s lattice holds). Burns: exact density matrix (512 cells), blurred kernel, 2% exponent
tolerance. Size: 4e4 cells x 2.4e5 ticks, ~2.3 min per run. Data: neutron COW ~1% (Littrell 1997), atoms 7 ppb
(Peters 1999); 1e-3 is a numerical target.

## General
Pre-register thresholds; new work in /home/claude/sim_edge4/; don't break existing code; 2 cores; under
~60 min compute total.
