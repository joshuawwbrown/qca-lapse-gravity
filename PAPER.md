# Emergent gravity as a lapse gradient in a quantum cellular automaton

*The T-substrate model*

**Working paper, December 2026.** Concept and rule choices: Joshua Brown. Simulations, analysis and text: Claude
(Anthropic), with Fable 5.2 sub-agents for plan critiques and simulation builds.

**Status.** Speculative. This is a predictive toy model, not a claim about how the universe works. Every number below
comes from a simulation in `sims/` that can be rerun, or from arithmetic stated as such.

---

## Abstract

We describe a toy universe made of undetectable computing cells, far smaller than any measured length, that pass a
fuel ("T") between neighbours and run a local quantum walk. Particles are walk amplitudes whose internal phase turns
at their Compton frequency, and each phase rotation costs one unit of T. Gravity is not a force: each particle carries
a running total of the T shortage along its path, that total slows all of its phase rotations, and falling is simply
the gradient of that clock. The other half of light bending comes from "stretched space" implemented as extra cells
near mass. With about twenty-five tested rules the model reproduces, in 1D and 2D toy simulations,
- weak-field general relativity to first post-Newtonian order: redshift 0.835267 against 0.83527, light bending 4.00,
  Shapiro delay 2.00, perihelion advance 1.001, frame dragging 1.0036, and binary-pulsar wave amplitude 0.99;
- universal free fall for single particles and bound pairs;
- standard quantum statistics with no signalling: CHSH 2.828427, GHZ, photon bunching and fermion statistics.

The model makes several predictions that differ from standard physics. The sharpest new one ties the numeric
precision of the T layer to an experiment now being designed. Gravity sourced by a mass in quantum superposition
carries a second "version" only where the versions differ by more than the layer's precision. The proposed
gravity-mediated entanglement (QGEM/BMV) experiments therefore succeed only if T is stored with at least ~117 bits;
clocks already require at least ~67. We list what fails, notably lattice "doublers" in 3D and heating when cells are
inserted, and rank the open problems.

## 1. Motivation and method

The starting intuition (J.B.) is computational. If the universe were a computation, the speed of light would be one
cell per tick. Matter would be computation that burns fuel. Time would slow where fuel is scarce, and things would
drift toward where clocks run slow. Can a small set of local rules, run on cells far below any measurable scale,
reproduce relativity, gravity and quantum mechanics when viewed from far above?

The method is adversarial and empirical (see `METHOD.md`):
1. Each guess is turned into a precise local rule.
2. A second model critiques the test plan.
3. Pass thresholds are pre-registered.
4. A simulation ("theater") is built and run.
5. The result is compared against a named measurement (`OBSERVATIONS.md`).

A failing guess is reported as failing, and the smallest rescue that passes is then tested in turn. Many of the
model's rules are such rescues, and Section 6 lists the rejected alternatives because they constrain any successor.

## 2. The model

The full rule list with evidence is `RULES.md`. In outline:

**Cells and growth.** Space is a network of cells and links, with no coordinates: distance is hop count. In 3D the
cells form a labelled tetrahedral mesh grown from a regular crystal. Expansion is the oververse inserting new cells,
in pairs, each bringing its own T. The insertion rate (3H per cell) is an input.

**The T layer.** Each cell holds a T level and each link a current. These carry undamped first-order waves at one hop
per tick in ten species:
- one pressure species (clock and energy);
- three streaming species (momentum, giving frame dragging);
- six stretch/shear species (the second half of light bending, and gravitational waves).

Four conservation laws and four gauge freedoms leave two wave polarisations, as in general relativity. Sources are
total energy, plus the gravitational field's own energy and stress with a plus sign. The sink subtracts the birth
schedule.

**Matter.** A particle is a set of walk amplitudes per cell. Each tick its components mix by the angle θ·f and then
shift. Here θ = mc²t/ħ is the mass in cell units, and f the local clock rate. Momentum is the phase gradient. Each
phase rotation costs one unit of T:
- the "sleep" part is m/γ per own tick;
- the "hop" part is pv per hop;
- together they equal the total energy.

Massless particles have no rest clock. "Sleep" is a stay amplitude, not a classical timer, because timers signal.
Bound states use an *unslowed* phase per crossing between opposite movers; slowing bonds by the clock violates the
equivalence principle by ~10¹².

**Gravity.** Each packet carries the signed running total U of the T current along its path, plus a local level term
(ten totals for ten species). Its clock is f = exp(−U)[1 − (U/U*)³] with U* ≥ 1.6. Clocks really stop at U = U*, but
every stop is temporary. Falling is the gradient of f, applied once per phase rotation. Stopped cells keep drawing T
(so their pull tracks their contents) and reflect arriving packets. Stretched space is extra cells: density f⁻² per
axis near mass, joined by 12–16-column raised-cosine splices.

**Quantum layer.** Each open question is one sparse table of joint amplitudes over its packets' labels. A detector
projects only what it measures and posts the outcome on a non-local board, which every copy reads before ticking. The
board is non-local, but it never transmits a signal.

**Superposed sources.** The T layer is stored at a fixed precision ε (Section 4.3).

## 3. Results that match known physics

| Quantity | Model | Target | Evidence |
|---|---|---|---|
| Redshift ratio between two radii | 0.835267 | 0.83527 | `sim_sm`, `sim_outflow` |
| Light bending (1D graded mesh) | 4.001 | 4GM/c²b | `sim_tenflow` (m1) |
| Shapiro delay | 2.004 | 2 | `sim_tenflow` (m1) |
| Perihelion advance | 1.001 | 1 | `sim_tenflow`, `checks4` |
| PPN β, γ | 1.000, 1.0016 | 1, 1 | `sim_edge` item 0 |
| Frame dragging | 1.0036 | Lense–Thirring | `checks4` |
| Binary wave amplitude; non-tensor share | 0.988–0.990; 0.12% | 1; 0 | `sim_edge` item 2 |
| Gravity of light on a body | 2.000 × dust | 2 | `sim_edge` item 4 |
| Universal fall (single particles) | 1.3 × 10⁻⁴ | 0 | `sim_outflow` |
| Bound pair fall, no gadgets | 1.004 → 1.001 (residual ∝ m^0.9) | 1 | `sim_composite` |
| Gravimeter phase | 1.5 × 10⁻⁵ of band theory | 0 | `sim_dec20_C` |
| CHSH, every resolution order | 2.828427 | 2√2 | `sim_quantum` |
| No signalling | ≤ 10⁻¹⁶ | 0 | `sim_quantum`, `sim_sm`, `sim_dec20_B` |
| Bunching, fermion statistics | to 10⁻¹⁶ | permanents, determinants | `sim_edge4` item 9 |
| Interference with stay-amplitude sleep | 0.9994–0.99999 | 1 | `sim_sm` |
| Pulse stretch, z = 0.5–3 | within 0.1% | standard | `sim_growth` |
| Growth of a density lump | 6.03 | 6.01 | `sim_edge` item 3 |
| Black-hole shadow | +5.0% (U* = 4), +7.6% (U* = 2), ≈ +10% at the allowed edge U* = 1.6 | EHT −8 ± 9% | `sim_dec14` (t3) |

Dark matter is ordinary cold matter, and the expansion history is an input. Neither is a prediction.

## 4. Three results from the December 2026 rounds

### 4.1 Gravity from flow reduces to a packet-carried clock

The author's idea was that gravity is T outflow: particles prefer links along which T has flowed. Tested literally,
outflow and inflow turn out to be the same number seen from the two ends of a link. Read with its sign, summed along
the path, and with a level term added, it is exactly the packet-carried running total. A cell that senses its own
inflow measures force rather than potential (its inflow falls as r⁻²), and reading the local level instead gives
only 5 × 10⁻¹¹ of the GR redshift.

Every variant of when the clock nudges the particle was tested:
- per phase rotation: universal fall to 1.3 × 10⁻⁴;
- per hop: no fall;
- per tick: heavy particles fall slower;
- clock plus a separate lean: falls twice as fast.

Only the first works. (`sim_outflow`, `sim_sm`)

### 4.2 Stretched space as extra cells, and the doubler problem

Light bending needs both slower clocks and stretched space. Slowing hops breaks composite free fall
(the staggered-coin rule gave fall ratios 1.05 to 0.88 depending on mass), and slowing the bond as well gives
η ≈ 1.8 × 10⁻³. Putting the stretch into the *number of cells* keeps both. In
1D: composite fall 1.004, bending 4.001, Shapiro 2.004, perihelion 1.001.

In 2D, light loses a fraction of a beam at each seam where a mesh column starts:
- Ordinary reflection is exactly q/4 per seam, with q the wavenumber in cells. For real light (q ~ 10⁻²⁸) this is
  negligible.
- A topological floor remains: the lattice's X/M doubler valleys see each column start as half a flux tube. With
  12–16-column raised-cosine splices this floor is 2 × 10⁻⁸ to 8 × 10⁻⁹ per radian of bending, 110–300× below the
  bound from Earth's heat flow.
- Matter crossing seams leaks into massless doublers, which gives a nucleon lifetime of ~10²⁴ yr against SNO+'s
  9 × 10²⁹ yr. This is the lattice fermion-doubling problem.

Wilson-type "gadgets" (local unitary bond swaps) gap every doubler family in 2D. Leaks fall to ≤ 2 × 10⁻¹⁹, and the
lunar-drag and Earth-heating margins rise to 1.7 × 10¹⁶ and 9.5 × 10¹⁷. Regressions with both gadgets keep light bending, Shapiro
delay, perihelion and the gravimeter, but the gadget has two side effects:
- It gives massive walkers a limiting speed 0.282θ above light's. A nucleon would be 5.4 × 10⁻²¹ faster than light at
  a Planck tick, against a cosmic-ray bound of order 10⁻²³.
- A 1D bound pair falls wrong by about its binding fraction.

In 3D the two-component walk has no rest gap at all. Four components are needed (as for Dirac's electron), with a
palindromic tick order. A "twisted" gadget built on the fifth anticommuting matrix gaps the doublers with no shift in
limiting speed or free fall at k = 0 (equal to the ungapped tick to 3 × 10⁻⁸). Its high-momentum terms are
negligible (dv/c ~ 10⁻²⁹ at 10²⁰ eV). (`sim_dec20_E`, `sim_dec21`)

**Composites under a gadget.** The bound pair's wrong fall comes from the bare contact bond. Under any gadget it puts
about 20% of the pair on partners with negative energy, against 9 × 10⁻⁶ ungapped, and no bond placement fixes this.
Projecting the contact onto the exact null space (a two-walker bond of range 2, "Z₂") fixes it in a 1D two-walker
test, extrapolated over 8–16 decades in θ:
- At β = 0.002 the power laws for |(R−1)/β|, anchored at θ = 10⁻⁴, are approximately 0.582 θ^1.0395
  with the twisted gadget and 1.623 θ^0.9959 with the Wilson gadget. Both are close to linear, as is the ungapped control.
- At a nucleon's θ this is ~10⁻²⁰ at a Planck tick, against 3.1 × 10⁻¹² required.

**Light's dispersion and cosmic rays.** The gadget adds +0.149k² to light's dispersion along the crystal axes. That
makes high-energy light, and protons above 6.5 × 10¹⁸ eV (at a Planck tick), faster than soft light on 11.6% of
directions, and such protons would radiate. If the observed 10²⁰ eV cosmic rays are protons, they then require either a tick of at most
4.2 × 10⁻³ Planck times (0.24 for iron; kinematics only) (7 × 10⁻⁴ for the 2.44 × 10²⁰ eV Amaterasu event), or that coefficient below 2.6 × 10⁻⁶. The
palindromic tick on its own has light dispersion ≤ 0 in every direction, so the fix to look for is a gadget that adds
nothing to light's k² term.

**Inserting cells.** In 1D a new cell born empty and ramped in as a "fractional cell" is an isometry and stays cold.
Heat is 0.26 T^−1.52 at rest plus 5.9 q² T^−0.52 when moving, within Earth's heat budget after ~10²⁰ ticks. On the
gapped 2D mesh the same rule is cold at rest but still heats matter crossing the new row.

### 4.3 Gravity of a mass in superposition: precision merge

Nobody has measured the gravitational field of a mass in spatial superposition. The record superposition is a cluster
of ~7,000 sodium atoms (~2.7 × 10⁻²² kg; Nature, January 2026, see `docs/plans/dec20_sources.md`). In one shared 1D kernel we compared ten rules for what sources the T layer
when the source is in two places (`sim_dec20_B`, table `results/b5_table.txt`):

| Rule | Signals? | Gravity-mediated entanglement | Verdict |
|---|---|---|---|
| Mean field, conditioned on postings | yes (3.9 × 10⁻⁴; 4.7 × 10⁻³ reading the place) | no | excluded |
| Mean field, never conditioned | no | no | fails Page & Geilker 1981 |
| Hidden pre-chosen branch | yes (≥ 0.207) | no | excluded |
| Last resolved place, instant update | yes (6.8 × 10⁻³) | no | excluded |
| Last resolved place, update at c | no | no | needs a separate resolution rule |
| Merge to a sampled branch | no | no | kills all interference |
| Burn record (old rule 22) | no | no, ever | survives; noise conflict C1 |
| One T version per branch | no | yes (Bose et al. numbers: 0.078) | survives |
| Per branch + resolution at cost E_G | no | only if κ > 189 | survives in a (κ, R0) window |
| **Precision merge** | **no** | **only if ε < 7.4 × 10⁻³⁶** | **adopted** |

Under precision merge the T layer keeps one version per branch only where the branches' fields differ by more than ε.
Elsewhere it holds one version equal to the weighted mean, updated from board postings at light speed. Consequences:
- At ε = 7.6 × 10⁻²¹ (just fine enough for clocks), no laboratory object needs a second version. With
  ε below 7.4 × 10⁻³⁶ (≥ ~117 bits), QGEM-scale masses do.
- A 10²⁰ kg planetoid split by 1 m needs one only within ~3,126 km of itself.
- The T bill is not doubled: cost is per branch weight.

The author's symmetric experiment separates the rules:

| Split | Mean field | Per branch | Resolving rules |
|---|---|---|---|
| 180°, test mass centred between the branches | no kick, indistinguishable from "no gravity" | ±K, 1 bit of entanglement | one random kick per run |
| 90° | one spot at K/√2 on the diagonal | two spots on the axes | one spot on an axis |
| Three-way, weights 0.3/0.4/0.3 | one spot at 0.4K | three spots, 1.57 bits | one spot per run |

**Prediction.** QGEM/BMV-type experiments (~10⁻¹⁴ kg, ~0.63 rad gravitational phase) see entanglement only if the T
register holds at least ~117 bits. Between ~67 bits (the clock bound) and ~116 bits they see none.

### 4.4 Fixed-point clocks

If each particle's per-tick phase is a fixed-point number, rounding would appear as a staircase in clock rate versus
height, and as composition-dependent free fall. The lattice aliases the staircase, so packets don't average it away
(η = 1.4 × 10⁻⁴ at 14 bits, 5.9 × 10⁻⁸ at 28 bits in the toy). Carrying the remainder makes the long-run rate exact,
but neighbouring cells ticking out of step then lose overlap (0.163ε² per tick) and heat (0.349ε²).

Bits of a radian needed per tick angle, as a function of tick length t:

| Rule and limiting measurement | Bits needed |
|---|---|
| Rounded, mm clock redshift | 159.3 − log₂(t/t_P) |
| Carry, Earth's heat flow | 149.5 − log₂(t/t_P) |
| Carry, 70 s matter-wave hold | 73.6 − ½ log₂(t/t_P) |

A 128-bit angle would need carry and a cell between ~4.8 × 10⁻²⁹ m and the cell bound (8 × 10⁻²⁸ m in the Dec 13
review; about 4 × 10⁻²⁸ m with today's 3D tick, whose light dispersion reaches 0.60). The cosmic-ray bound of
Section 4.2 closes that window unless light's dispersion is repaired. At a tick of 4.2 × 10⁻³ Planck times the needs
are roughly 158–170 bits (carry to rounded; the two sim rounds use tick conventions that differ by a factor of
2 to 4, worth about 2 bits). (`sim_dec20_A`, `sim_dec21`)

## 5. Predictions that differ from standard physics

1. **Gravity-mediated entanglement depends on T's precision** (Section 4.3). Null below ~117 bits.
2. **Achromatic light loss in gravitational fields.** About 10⁻⁸ per radian of bending into doubler valleys. This
   holds without doubler gadgets; with gadgets it is exactly zero below the gap.
3. **Black holes without horizons.** Clocks stop temporarily at U* ≥ 1.6, and stopped cells reflect. The shadow is
   about +5% to +10% larger than in GR, depending on U*. If the stop were abrupt, ringdown echoes would follow at
   27–274 GM/c³ (8–81 ms for 60 solar masses); under the adopted smooth stop light takes so long to reach the stopped
   region that echoes arrive far too late to see (`sim_dec14` t3).
4. **Light speed changes with energy squared**, differently along crystal axes. LHAASO's time-of-flight limit puts
   the cell below about 4 × 10⁻²⁸ m with today's 3D tick (8 × 10⁻²⁸ m with the older estimate).
5. **Sub-Planck ticks, or a better light rule.** With the current 3D doubler gadget, cosmic rays (if they are protons) force a tick
   below ~1/240 of a Planck time. Clocks then need roughly 158–170 bits per tick angle: 256 bits passes, 128 does not. A gadget that
   adds nothing to light's high-energy dispersion would lift this bound, and a 128-bit clock with cells of
   4.8 × 10⁻²⁹ m up to the cell bound would be possible again.

## 6. What failed (constraints on any successor)

These rules were tested and rejected:
- **Cells and T:** cells cloning themselves; newborns taking half their neighbours' T (excluded by ~10³¹); damping or
  diffusive sharing in the T layer.
- **Reading the clock:** from local inflow (gives force, not potential).
- **Applying the clock:** per-hop or per-tick gravity nudges; a separate gravitational lean.
- **Light and bonds:** slowing hops by the clock to bend light; slowing bonds by the clock.
- **Blocking:** pure blocking with no reflection (signals, deadlocks, breaks bunching).
- **Timers:** classical per-cell sleep timers (signal).
- **Superposed gravity:** mean-field gravity of superpositions in both forms; gravity from a hidden branch.
- **Mesh:** abrupt or Gaussian seams.
- **Doublers:** the 2D Wilson gadget as a final answer, since it makes matter's limiting speed exceed light's
  (Section 4.2).
- **Bonds under a gadget:** the bare contact bond, which makes bound pairs fall wrong by about their binding
  fraction.
- **New cells:** splitting or copying a neighbour's contents into a new cell.

## 7. Open problems

See `OPEN_PROBLEMS.md`. In short:
- a 3D doubler gadget that adds nothing to light's high-energy dispersion;
- cell insertion that keeps moving matter cold in 2D and 3D;
- what triggers a resolution, and where the board's table lives;
- a cell-local form of precision merge;
- ringdown and rotating black holes;
- what sets the birth schedule;
- the growth rules together in 3D.

Not attempted: spin, charge, the other forces, and why particle masses (phase rates) take the values they do.

## 8. Reproducing

Each folder in `sims/` has `run_all.sh` and a README. `scripts/smoke_test.sh` reruns the December 2026 rounds
(about 20 minutes on 2 cores) and compares the outputs with the stored results. Earlier rounds take longer; see each
folder.

## Acknowledgements

The model's ideas and every rule choice are the author's. The rules were stress-tested by repeated adversarial
critique. Errors that remain are ours.
