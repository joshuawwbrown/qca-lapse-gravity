# Plan J: cell state machine + phase-cycle T cost + flow-only T layer (author's design, Dec 14-15)

Context: /home/claude/review_final/REVIEW.md, /home/claude/sim_dec14/ (latest results), /home/claude/sim_c1/,
/home/claude/sim_c2/, /home/claude/sim_edge*/, /home/claude/sim_quantum/, /home/claude/sim_burns/, /home/claude/checks4/.

## Design under test
Cells are simple state machines:
- State A (armed): empty; costs nothing.
- State B (holding, asleep): holds one packet (type, scalars incl. momentum/phase, movement timer counted in the
  cell's own ticks). Photons never sleep (hop on the next available tick).
- State C (computing): entered on timer expiry or on an arriving packet (interrupt): single-particle update or
  two-packet interaction, then back to B with a new timer, or eject to a neighbour.
- Ejection only when the receiving cell can accept (armed/funded); stopped cells REFLECT arriving packets
  (Dec 14 rescue of blocking).
T cost: one T unit per phase rotation. Split: sleep cost per own tick proportional to rest mass (rest phase rate
m c^2 / h); hop cost proportional to momentum (phase advanced per cell crossed). Total burn rate = energy.
Tiny battery: a cell's tick rate equals its T inflow rate. A cell that lacks T for its next operation waits but
keeps drawing T for everything it holds (outstanding demand; replaces "debt").
T layer: a pure flow model (pressure per cell + current per link, nearly frictionless wave dynamics, ripples at c),
with NO tallies stored in cells; cells only sense their T inflow (and its direction). Clock stop: tally-equivalent
(flow-derived) threshold reaching zero, f = exp(-U)[1 - (U/U*)^3] in the weak/strong field with U* >= 1.6.
Cells inserted by the oververse in pairs, newborns bringing their own T. Informative random events with board
back-action remain a separate rule (regime G), breathing form.

## Tests
1. Kinematics: in uniform plentiful T, group velocity vs momentum for massive packets and photons; burn rate vs
   speed must equal gamma*m (sleep part m/gamma + hop part gamma*m*v^2); internal clock (decays/phase) runs at
   1/gamma; no kink or staircase at low speed (optical clocks see smooth dilation at ~10 m/s - verify source).
2. Gravity from the flow layer alone: redshift, light bending (4GM/c^2 b), Shapiro, perihelion (beta = 1), frame
   dragging, GW polarisations - does a pure pressure+link-current flow carry what the ten tallies did? If not,
   identify the minimal extra flow state.
3. Battery calibration: (a) clocks must resolve gravitational redshift differences of ~1e-19 across ~1 mm (JILA
   2022, Bothwell et al. - verify); derive the constraint on battery size / refill granularity; (b) photon
   dispersion: finite phase precision per hop implies a maximum momentum per cell; compare with LHAASO GRB 221009A
   limits (https://arxiv.org/abs/2402.06009v3); (c) report the allowed battery-size range, if any.
4. Quantum checks with the state machine: no signalling with sleeping/interrupted/reflecting cells (Bob < 1e-9),
   interference, Bell (2.828), two-photon bunching, per-copy timers (no merging).
5. Stopped core: pull proportional to contents with outstanding demand; reflection; echo delay.

## Version 2 after Fable critique (overrides above; scratch /tmp/critique_sm/ - copy what you need)
Run order 4, 2, 5, 1, 3 (~20 min compute).
1. Write the state machine in the amplitude basis: "sleep" is a stay amplitude (stored rule A, staggered coin);
   per-copy label timers allowed only as the stored queue; no classical cell state that differs between branches.
   State where a superposed packet's T demand is drawn (amplitude-weighted vs record-sourced).
2. Replace "cell senses inflow" with a packet-carried integral: the packet accumulates U (T0 - level per tick,
   link current / c^2 per hop). Test three gravity variants: level-read (expect redshift < 1e-6 of GR),
   packet-carried scalar (expect redshift 0.83527 within 1e-4, bending 4.00 and Shapiro 2.00 within 1%, frame
   dragging 0 i.e. ~ +993 arcsec/century preferred-frame error, tensor share < 1e-3), and ten flow species in a
   per-cell frame with ten integrals per packet (expect frame dragging and tensor waves restored).
3. Drop occupancy-keyed acceptance ("armed" must not block a second boson).
4. Test 4 (quantum): three timer variants (label timers, occupancy-keyed, whole-tick timer) and three demand
   variants (amplitude form, expectation-sourced with stop threshold, record-sourced). Expect label timers
   shifts < 1e-9, norm 1, visibility < 0.2 when arm timers differ; occupancy-keyed shift 0.5;
   expectation-sourced with a stop threshold Bob shift up to 0.5; amplitude form passes.
5. Test 5: stopped core with demand running: pull/content 1.000 within 1%; without demand 0.65, 0.35, 0.18 at
   loads 2, 4, 8; echo delay 18.1 GM/c^3 at U* = 1.6. Resolve inconsistency: tick rate = inflow vs stopped cell
   still drawing.
6. Test 1: compare an additive tick budget (expect 6e7 x the relativistic shift at 10 m/s, ruled out by Chou 2010
   https://tf.nist.gov/general/pdf/2447.pdf) with the walk (passes); state that the energy split is an identity.
7. Test 3: battery size is not derivable in steady state. Instead report bounds on tick-timing noise D (JILA
   https://arxiv.org/abs/2109.12238v1 gives D < 4.8e-31 s; 70 s caesium hold gives 2.0e-54 s), cell size
   (LHAASO, 8.0e-28 m) and supply rate (> 1.6 units per Planck tick if hops wait for T). Verify these.
8. Define unit, tick and rotation explicitly (a photon hop costs a/lambda units).

Pre-register thresholds; new work in /home/claude/sim_sm/; don't modify existing simulators; 2 cores, 7 GB.
