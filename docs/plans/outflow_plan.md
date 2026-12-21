# Plan K: gravity from T outflow (author's idea, Dec 15)

Idea: gravity is read from the outflow of T from the cell a packet is leaving, not from inflow.
- Steering: a packet leaving a cell leans toward the links along which T is flowing out (toward masses).
  Implemented as a phase tilt (momentum turned smoothly), not a probability bias.
- Clock: the packet's running total U accumulates outflow along each link it crosses (link current / c^2
  per hop, plus T0 - level per tick if needed); clock rate f(U), and hop rate f^2 for the full light bending.
- Mass independence: more energetic packets get more updates per second; each nudge must scale so that
  acceleration is the same for all (phase picture should do this automatically).

Builds on: /home/claude/sim_sm/ (packet-carried U, stay-amplitude sleep, staggered coin),
/home/claude/sim_edge4/ (walk gravimeter), /home/claude/checks2/ and /home/claude/checks3/ (nudge rules: tick
counting drags; random timing heats; current/level nudges), /home/claude/sim_c2/ (light bending rule).

## Tests (pre-register thresholds)
1. Universality of free fall: packets of several masses and energies (and a composite) fall at the same rate
   within 1e-3 (numerical); report the scaling.
2. No drag or heating: orbit energy and angular momentum conserved over several orbits (2D); compare with the
   probability-bias ablation (expect heating/drag) and a tick-counting ablation.
3. Light: bending 4.00 GM/c^2 b and Shapiro 2.00 within 1%; steering-only ablation gives 2.00 (half).
4. Clock: redshift from the outflow running total matches the potential (0.835 reference used before) within 1e-3;
   steering-only/current-only reading gives force not potential (expect ~1e-10 of GR).
5. Mercury: perihelion within 1% of GR (beta = 1).
6. Quantum sanity: phase-tilt steering keeps norm, interference, no signalling.
## Version 2 after Fable critique (overrides above; scratch /tmp/outflow_crit/chk.py - copy it)
Finding: in the frictionless layer link current / c^2 equals the tally difference across the link (per-link outflow
is the force); the cell left's outflow equals the cell entered's inflow; with a signed current Plan K equals the
packet-carried-U variant already run (sim_sm t2). Steering is the clock gradient - one mechanism, no separate tilt.
Exact form: momentum gain per rotation = 2 pi x link current / c^2, once per rest rotation and twice per hop
rotation; H = f sqrt(m^2 + f^2 p^2) (coin angle m f plus rule A's f^2 hop).
Required: signed current on the link crossed plus a rectified (outflow-only) ablation; tilts counted per phase
rotation (not per hop or per tick); keep the level term; compare falls with the packet-bundled lattice eikonal;
composite = two-body walk with interaction phase scaled by f; drop the energy-conservation test (cite stored
ablations); perihelion is a rerun; replace quantum test by a branch-U mismatch check.
Minimal run (~10 min): K1 1D walk, five tilt variants (per rotation, per hop, fixed per tick, clock+tilt double,
rectified), three masses, two speeds; K2 radial flow with signed, rectified, current-read, no-level-term readings;
K3 rays for three weights plus perihelion; K4 two-body composite; K5 branch-U mismatch.
Pre-registered: own-rotation tilt falls within 1e-3 of eikonal for all masses/speeds, composite 1.000 (unscaled
interaction phase gives excess = binding fraction); per-hop tilt 0 within 1e-3 g; fixed tilt ~1/E; double 2.000;
rectified half-strength steering; light with unslowed hops weight E: bending 2.00, Shapiro 0.00; weight 2E: 4.00 and
0.00; rule A: 4.00 and 2.00; redshift 0.83527 within 1e-4; current-read ~ (cell/r) x GR ~1e-2, exponent -2; no level
term: parked clocks show 0; perihelion 1.001.

New work in /home/claude/sim_outflow/; don't modify existing simulators; 2 cores; under ~40 min compute.
