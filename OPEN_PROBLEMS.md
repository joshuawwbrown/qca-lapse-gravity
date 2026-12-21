# Open problems (ranked)

These are the places where the model is incomplete, in tension with data, or simply untried. Each entry says what is
known, where the evidence is, and what would count as a solution. Fresh ideas are welcome: the right answer may be
something neither the author nor standard physics has considered. Please follow `METHOD.md` (plan, critique,
pre-register, run, report failures plainly).

## 1. Light's high-energy dispersion under the doubler fix (the sharpest current problem)
**Known.** Any simple lattice walk carries "doubler" copies of each particle (Nielsen-Ninomiya theorem); unfixed,
mesh seams turn nucleons into massless doublers (lifetime ~1e24 yr vs SNO+ 9e29 yr). In 3D the working recipe is four
components, a palindromic tick and a "twisted" gadget: doublers gapped, no limiting-speed or free-fall shift, and with
the Z_2 bond (rule 14) universal composite fall in a 1D two-walker test. BUT the gadget adds +0.149 k^2 to light's dispersion along the axes,
so on 11.6% of directions ultra-high-energy protons outrun soft light and would radiate; observed 1e20 eV cosmic rays (if protons)
then need a tick <= 4.2e-3 Planck times (or the coefficient <= 2.6e-6). The palindromic tick alone has light
dispersion <= 0 in every direction (max -0.0004). See `sims/sim_dec21/results/f2_band.txt`, `sims/sim_dec20_E/`.
**Solved when:** a local unitary 3D gadget gaps all doublers, keeps the zero-momentum benefits above, and adds no
positive k^2 term to light in any direction (or cancels it to < 2.6e-6). Then check seams and composites in 3D.
The older 2D Wilson gadget also gives massive particles a limiting speed above light's (0.282*theta): not usable.

## 2. Cells inserted under MOVING matter without heating, in 2D/3D
**Known.** Sudden insertion is excluded by ~1e31 (Earth heat). In 1D, a cell born empty and ramped in as a
"fractional cell" (an isometry) is cold at rest and when moving (5.9 q^2 T^-0.52). On the gapped 2D mesh the same
idea is cold at rest (1.0 T^-1.23) but matter crossing the new row still heats (h ~ 0.8-10 at q = 0.098, worse for
slower ramps). Diagnostic: the new slot's state stays at high energy in 1D but sweeps through the low band in 2D.
See `sims/sim_dec21/` (f3_ring, f3_mesh2d). **Solved when:** a 2D link path keeps moving matter cold with heat falling
in q (real q ~ 1e-28) and T, below h < 1.6e-31 per nucleon per half-year swing of the Sun's potential.

## 3. What triggers a resolution, and where the board lives
**Known.** The board (one joint amplitude table per open question, resolved by "detectors") reproduces quantum
mechanics exactly, but it is an exact state-vector calculation: its table doubles with each scattering (conflict C7),
and "detector" is not defined at the cell level. The old rule 22 (random burns as weak measurements) supplied an
objective trigger; with precision merge adopted as the working gravity rule, the trigger is open again.
**Ideas to test.** Board capacity as a physical limit (prediction: GHZ/cat states fail above some size; current record
120 qubits, arXiv:2510.09520). Resolution when a superposition's T versions would exceed precision (links to rule 26).

## 4. Precision merge in cell-local form
**Known.** Rule 26 works in a 1D kernel where branches share cell labels. On the graded mesh, branches with different
mass positions have different cell layouts; recombining a mass needs cells to be identified across branches. "Weighted
mean updated at light speed from postings" needs a local mechanism. See `sims/sim_dec20_B/`.
**Solved when:** a local rule implements the merge on a mesh, passes no-signalling and re-merges versions.

## 5. Ringdown and rotating black holes (conflict C6)
**Known.** The model's own l = 2 mode rings 24-27% higher in frequency than GR's; GW250114 allows 0 to +4% in one
analysis. The model has no rotating solution. Stopped cores reflect; echoes (27-274 GM/c^3) only if the stop is abrupt, effectively never under the adopted
smooth stop.
**Solved when:** a rotating compact object under the current rules gives a ringdown within the GW250114 range.

## 6. The birth schedule and expansion (conflict C4)
**Known.** The scheduled density must equal the mean density to 0.1%; nothing in the rules sets it. H(z) is an input.
Expansion from a random start is unresolved. **Solved when:** a local rule ties births to matter and reproduces H(z)
without input (DESI DR2 hints at evolving dark energy at 2.8-4.2 sigma; see OBSERVATIONS.md, value recalled).

## 7. Growth rules together in 3D (conflict C5)
Kuhn mesh, clock rule D, inheritance rule (a), isometric births, sink minus schedule, no damping, all in one run:
wave-front roundness across mixed generations, gravitational-wave amplitude vs 1/a, photon scatter over six doublings.

## 8. The bit budget and why a word size
**Known.** Tick angles need ~124-160 bits if rounded at a Planck tick (one bit less per doubling of the tick), fewer
with carry; the T register needs >= 67 bits for clocks, and >= 117 bits would make gravity-mediated entanglement
visible. A 128-bit angle needs carry and cells of 4.8e-29 m up to the cell bound, a window currently closed by problem 1.
**Open:** is there a principled reason for a word size, and does carry heating (0.349 eps^2 per tick) have a cleverer
fix?

## 9. Light dispersion and anisotropy
Light speed changes with energy squared, differently along crystal axes (3D palindromic + twisted: +0.149 on (100),
-0.41 on (110), -0.60 on (111)). LHAASO time-of-flight gives cell < 8e-28 m with alpha 0.10-0.13, about 4e-28 m with |alpha| up to 0.60; problem 1 gives
the superluminal side.

## 10. Not attempted at all
Spin as an observable, electric charge, the other forces, the Standard Model mass table (in this model, mass is a
per-type table of phase rates: why those values?), neutrino oscillation (a particle in superposition of masses),
Nordtvedt effect (C9, -0.018 where 0 expected, probably residue), matter's internal stress as a source (rule 7 of the
review, never run).
