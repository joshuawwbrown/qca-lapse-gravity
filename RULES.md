# Current rule set (as of 2026-12-21)

This is the working definition of the T-substrate model. Each rule says what it is, whether it has been tested,
and where the evidence is. Paths point into `sims/`. "Adopted" means the author (Joshua Brown) accepted it; "pending"
means it is the leading candidate but a test is still running or failed.

Status key: **T** tested and passing, **A** adopted but not directly tested, **P** pending / under test,
**X** tested and failing (kept for the record).

Notation: a *tick* is one local update of one cell; *f* is a cell's clock rate (1 = full speed); *U* is the
running total of T shortage a packet has passed through; *theta* is a particle's mixing ("coin") angle per tick,
which is its mass in cell units (theta = m c^2 t_tick / hbar).

---

## 1. Cells, links and growth

1. **Cells and links (T).** Space is a network of computing cells joined by links. There are no coordinates; distance
   is hop count. Updates happen in one definite hidden ("oververse") order. In 3D the cells are the vertices of a
   labelled tetrahedral mesh that starts as a regular (Kuhn) crystal. A random start fails (wave fronts not round).
   Evidence: `sims/sim_timeslice/`, `sims/checks/`.
2. **New cells are inserted by the oververse (A, Dec 14).** Cells do not clone themselves. A newborn brings its own
   T (copy rule), and cells are inserted in pairs. Splitting the parents' T leaves a permanent dip that radiates and is
   excluded by ~1e31 on gravitational-wave energy. Evidence: `sims/sim_dec14/`.
3. **All expansion is cell creation (T).** Matter sits still in its cells. The birth rate per cell is 3H(t), one birth
   per 4.84 Gyr today. The expansion history H(t) is an INPUT, not a prediction. Evidence: `sims/sim_growth/REPORT.md`.
4. **Clock rule D for births (T).** Each cell counts hidden-frame time; children get phases phase/2 and (phase+1)/2.
   Evidence: `sims/sim_edge4/` item 5b.
5. **A new cell is born empty and linked in as a "fractional cell" (P, Dec 21).** The link reflection that keeps
   the rest state is ramped in; this is an isometry. In 1D it is cold: irreversible heat 0.26 T^-1.52 at rest plus
   5.9 q^2 T^-0.52 for moving matter (T = ramp ticks, q = wavenumber), passing Earth's heat flow after ~1e20 ticks
   (~4e59 available). Sudden insertion is excluded by ~1e31; splitting or copying a neighbour is hot or not an
   isometry. On the gapped 2D mesh the rule is cold at rest but still HOT for matter crossing the new row (open).
   Evidence: `sims/sim_tenflow/` (m4b), `sims/sim_dec20_C/` (d_move), `sims/sim_dec21/` (f3).

## 2. The T layer (gravity's medium)

6. **T level and currents, first-order wave rule, one hop per tick (T).** Each cell holds a T level, each link a
   current. The layer carries waves at c. Evidence: `sims/checks4/`.
7. **No damping (T).** Any damping drags moving bodies (0.26 of the static pull at 0.3c for damping 0.01).
   Evidence: `sims/checks3/`.
8. **Ten flow species (T).** One scalar (pressure: clock and energy), three streaming (momentum: frame dragging), six
   stretch/shear (the other half of light bending; gravitational waves). Four conservation laws and four gauge
   freedoms leave two wave polarisations, as in general relativity. Frame dragging 1.0036 of Lense-Thirring; binary
   wave amplitude 0.988-0.990 of the quadrupole formula. Evidence: `sims/checks4/`, `sims/sim_edge/`, `sims/sim_sm/`.
9. **Sources: total energy, plus gravity's own field energy and stress (T).** Rest, kinetic and interaction energy
   with weight (1 + v^2/c^2); field energy and stress enter with a plus sign (beta 1.000, gamma 1.0016). A uniform
   T level does not pull. Evidence: `sims/sim_edge/` item 0, `sims/checks3/`.
10. **Sink = density minus the birth schedule (T).** Otherwise a uniform universe would have a growing tally.
    Evidence: `sims/sim_edge/` item 3.

## 3. Matter

11. **Particles are quantum-walk packets (T).** A particle is a set of amplitudes per cell (two components in 1D/2D;
    FOUR components are needed in 3D, see rule 22). Each tick the components mix by the angle theta*f and then shift.
    Momentum lives in the phase gradient. Occupation numbers per mode, no packet identities, no cap on bosons,
    fermion sign under sorting. Only norm-preserving local maps. Evidence: `sims/sim_edge4/`, `sims/sim_quantum/`.
12. **T cost: one unit per phase rotation (T).** A particle's internal clock turns at its Compton frequency
    (mc^2/h); the cost splits into a "sleep" part m/gamma per own tick and a "hop" part p v per hop, adding to total
    energy. Massless particles have no rest clock and pay only for motion. Evidence: `sims/sim_sm/`.
13. **"Sleep" is a stay amplitude, not a timer (T).** Classical per-cell states or whole-tick timers signal (Bob's
    result shifts 0.5). Evidence: `sims/sim_sm/` t4.
14. **Bonds: an unslowed phase per crossing (T), acting on the gapped "null-space" contact when doubler gadgets are
    on (P, Dec 21).** Forces that bind particles act as a fixed phase each time opposite movers cross (a Thirring-type
    contact). A bond slowed by the clock violates the equivalence principle by ~1e12 times MICROSCOPE. With doubler
    gadgets the bare contact puts ~20% of a bound pair on negative-energy partners and the pair falls wrong by ~its
    binding fraction, growing as theta falls. The contact projected on the exact null space ("Z_2", range 2) fixes it:
    At beta = 0.002, |(R-1)/beta| ~ 0.582 theta^1.0395 (twisted gadget) or 1.623 theta^0.9959 (Wilson),
    anchored at theta = 1e-4. The extrapolation is of order 1e-20 at nucleon theta. 1D only.
    Evidence: `sims/sim_composite/`, `sims/sim_dec20_C/`, `sims/sim_dec21/` (f1).

## 4. Gravity on matter and light

15. **Packet-carried running total U (T).** Each packet carries the signed sum of the T current on every link it
    crosses plus a local level term; a new packet copies its parent's total. With ten flow species there are ten
    totals per packet. Cells do NOT sense their inflow (the inflow gives force, not potential; reading the local level gives only 5e-11 of the GR redshift).
    Evidence: `sims/sim_sm/`, `sims/sim_outflow/`.
16. **Clock rate f = exp(-U) [1 - (U/U*)^3], U* >= 1.6 (A, Dec 14).** Clocks really stop at U = U*; every stop is
    temporary. Mercury stays exact (beta = 1). U* >= 1.6 keeps the black-hole shadow inside EHT's 2 sigma.
    Evidence: `sims/sim_dec14/`.
17. **Falling is the clock gradient, nudged once per phase rotation (T).** No separate steering. Everything falls
    together to 1.3e-4 in the toy. Per-hop nudging gives no fall; per-tick nudging makes heavy things fall slower;
    clock plus a separate lean falls twice as fast. Evidence: `sims/sim_outflow/`.
18. **Stopped cells keep drawing T and reflect packets (T).** A stopped core's pull tracks its contents (1.0000) only
    if its demand stays on ("outstanding demand"). Pure blocking signals and deadlocks; reflection fixes both.
    Echoes after mergers only if the stop is abrupt (27-274 GM/c^3); under the adopted smooth stop (rule 16) light
    takes far too long to reach the stopped region to see them. Evidence: `sims/sim_dec14/`, `sims/sim_sm/`.
19. **Stretched space is extra cells (T in 1D/2D).** Light bending's second half comes from MORE CELLS per unit
    length near mass (density f^-2 per axis: a graded mesh), not from slower hops. Slowing hops breaks composite free
    fall. 1D: composite fall 1.004, bending 4.001, Shapiro 2.004, perihelion 1.001. Evidence: `sims/sim_tenflow/`.
20. **Seams are raised-cosine splices of 12-16 columns (T in 2D).** Reflection is q/4 per seam (q = wavenumber in
    cells): negligible for real light (q ~ 1e-28). Hops reach 6-7 cells. Evidence: `sims/sim_splice/`,
    `sims/sim_floor/`, `sims/sim_floor_massive/`.

## 5. Doublers (lattice artefacts that must be suppressed)

21. **2D: Wilson-type bond-swap gadgets in x and y (T, with problems).** A simple lattice walk carries extra
    "doubler" copies of every particle (the Nielsen-Ninomiya / fermion-doubling problem). Without a fix, seams turn
    nucleons into massless doublers (lifetime ~1e24 yr vs SNO+ 9e29 yr). The gadgets gap all doubler families
    (H, X, M, Y): leaks drop to <= 2e-19. PROBLEMS (Dec 20): the gadget gives massive walkers a limiting speed
    0.282*theta above light's (a nucleon 5.4e-21 faster than light at a Planck tick vs a cosmic-ray bound ~1e-23),
    and a bound pair falls wrong by about its binding fraction ((R-1)/beta ~ -1 to -1.6, not shrinking with theta).
    Evidence: `sims/sim_wilson/`, `sims/sim_wilson_y/`, `sims/sim_dec20_C/`.
22. **3D: four components, palindromic tick, "twisted" gadget (P).** The two-component 3D walk has no rest gap.
    Four components with the tick order Sx C Sy C Sz C C Sz C Sy C Sx have no birefringence and second-order cone
    spread. A gadget acting through the fifth anticommuting matrix gaps the doublers (0.142-0.150) with no
    limiting-speed or free-fall shift at k = 0 (equal to the ungapped tick to 3e-8), and its high-momentum terms are
    negligible (dv/c ~ 1e-29 at 1e20 eV). With the Z_2 bond it gives universal composite fall in a 1D two-walker test (rule 14).
    PROBLEM: the gadget adds +0.149 k^2 to LIGHT's dispersion along the axes, making high-energy light (and fast
    protons) faster than soft light on 11.6% of directions. Observed 1e20 eV cosmic rays, if protons, would then radiate
    (vacuum-Cherenkov kinematics) unless the tick is <= 4.2e-3 Planck times or that coefficient is <= 2.6e-6. The
    palindromic tick alone has light dispersion <= 0 in every direction, so a gadget that adds nothing to light's
    k^2 term would remove the problem. Untested: seams, dynamics in 3D. Evidence: `sims/sim_dec20_E/`,
    `sims/sim_dec21/` (f2).

## 6. Quantum layer

23. **Questions and the board (T).** An open question holds one sparse table of joint amplitudes over its packets'
    labels. A detector projects only what it measures (probability |amplitude|^2); a resolution posts a board entry;
    every copy reads the board at the start of its tick. CHSH 2.828427 in every resolution order; no signalling to
    1e-16; GHZ, eraser, entanglement swapping pass. The board is non-local but never signals.
    Evidence: `sims/sim_quantum/`.
24. **Frozen-core rule (i): an outcome is fixed at posting (T).** Evidence: `sims/sim_edge2/` item E.
25. **Per-cell clock queue for whole missed ticks (T).** Evidence: `sims/sim_edge4/` item 5.

## 7. Gravity of a mass in superposition

26. **Precision merge (A, Dec 21).** The T layer is stored at a fixed precision eps. Where two branches' fields differ
    by more than eps, the layer carries one version per branch (gravity is quantum there); where they differ by less,
    it holds ONE version equal to the weighted mean, updated from board postings at light speed. Consequences:
    no signalling; Page & Geilker passes; at eps = 7.6e-21 (just fine enough for clocks) no laboratory object needs a second version; a 1e20 kg
    planetoid split by 1 m gets a second version only within ~3,000 km. Gravity-mediated entanglement in QGEM/BMV-type
    experiments is predicted ONLY IF the T register has >= ~117 bits (eps < 7.4e-36); clocks require >= ~67 bits.
    Evidence: `sims/sim_dec20_B/` (table `results/b5_table.txt`).
27. **Registered alternative: rule 22 of the Dec 13 review, the burn record (A, superseded as working rule).**
    Gravity reads only a classical record of random "burns" that also act as weak measurements. Predicts no
    gravity-mediated entanglement at all and a floor of gravity noise; suffers conflict C1 (its noise drives undamped
    waves). Surviving window R0 = 4.2e-9 to 4.2e-5 m. Evidence: `sims/sim_burns/`, `sims/sim_edge*/`.

## 8. Number representation

28. **Fixed-point clocks need ~124 (carry) to ~134 (rounded) bits per tick angle at the longest allowed tick, more
    for shorter ticks (T).** If the per-tick coin angle is rounded, clocks a
    millimetre apart would show a staircase: needs b > 159.3 - log2(tick/t_Planck) bits (atom-level angle). With carry
    (error diffusion) the long-run rate is exact, but neighbours ticking out of step leak overlap at 0.163 eps^2 per
    tick and heat at 0.349 eps^2: Earth's heat flow needs b > 149.5 - log2(tick/t_Planck). A 128-bit angle would
    need carry and a cell of at least ~4.8e-29 m; that window is CLOSED by rule 22's cosmic-ray bound unless light's
    lattice dispersion is fixed. With the current gadget (tick <= 4.2e-3 t_Planck) the needs are roughly
    158-170 bits (the two rounds use tick conventions differing by 2-4x): a 256-bit word passes. Evidence: `sims/sim_dec20_A/`, `sims/sim_dec21/`.

## 9. Rules that were tested and rejected (do not reintroduce without new evidence)

- Cells cloning themselves; newborns taking half their neighbours' T (radiating dip).
- Pure blocking with no reflection (signals, deadlocks, breaks photon bunching).
- Clock read from a cell's local inflow (gives force, not potential).
- Per-hop or per-tick gravity nudges; clock plus separate lean; outflow-only counting.
- Hops slowed by the clock ("staggered coin"): breaks composite free fall.
- Bonds slowed by the clock.
- Damping in the T layer; diffusive T sharing.
- Mean-field gravity of superpositions (signals if conditioned instantly; fails Page-Geilker if never conditioned);
  gravity from a hidden pre-chosen branch (signals, >= 0.207); gravity from the last resolved place updated
  instantly (signals).
- Abrupt mesh seams; Gaussian or short (8-column) splices.
- Integer "hop every N ticks" motion (the walk has no such counter; speeds between c and c/2 would be impossible).
