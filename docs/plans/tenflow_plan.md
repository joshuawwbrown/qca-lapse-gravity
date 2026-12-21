# Plan M: ten flow types in 3D, and light bending from stretched space (resolves the composite tension)

Context: /home/claude/sim_composite/ found no rule in hand gives both full light bending and composite free fall:
slowing hops by f^2 in amplitude (staggered coin, rule A) breaks composite universality; the plain clock rule with an
unslowed bond is universal but gives half the light bending. Candidate: the second half of light bending comes from
space itself - effective cell spacing / link length set by the spatial (stretch) part of the ten flow types - not from
slowing hops. Ten-flow background: /home/claude/checks4/ (p3 lattice), /home/claude/sim_sm/ (ten species,
gravitomagnetism 1.003-1.007, non-tensor <= 2.8%), /home/claude/sim_edge/ (field energy and stress feed all tallies).

## Tests
1. Spatial-metric light rule: implement "hop across a link whose effective length is stretched by 1/f" (e.g. hops
   counted as advancing a fractional distance, or link-length weights from the stretch flow), with the clock rule.
   Check light bending 4.00 and Shapiro 2.00 within 1%, AND composite free fall universality (reuse sim_composite
   coin-world machinery and the unslowed per-crossing bond) within the lattice-residual scaling. Also redshift and
   Mercury (beta = 1, gamma = 1).
2. Ten flow types in 3D with packet-carried ten running totals: frame dragging around a rotating ring (vs
   Lense-Thirring), orbiting pair waves (plus/cross share and quadrupole amplitude), and orbit drag/heating over
   several orbits.
3. Quantum sanity of the new hop: norm, interference, no signalling (1D two-packet as before).
## Version 2 after Fable critique (overrides above; scratch /home/claude/sim_tenflow/critique_scratch/)
Key argument: unitary unit hops conserve slot flux, so slower coordinate light needs more slots - extra cells (graded
mesh, density f^-2 per axis) or extra internal states (which broke the composite bond). So "stretched space" = more
cells per far-coordinate length.
1. 1D part (R, Shapiro, redshift, perihelion) registered as regression only (exactly the coin world relabelled; R = 1.0041).
2. Decisive Test 1: 2D graded mesh (rows gain cells at dislocations); measure heading vs cell-count prediction (within
   5%) and beam loss per radian of bend (kappa) at three k (massless) and slow massive packets (v ~ 0.45c), with two
   column-start rules (reflect, Y-junction), plus one more local rule if you can think of a better one.
   Requirement: kappa < ~5e-6 (defect heating: Earth in the Sun's field gives 1.0e19 x kappa W vs ~47 TW geothermal
   heat flow, recalled - verify if possible). Critic's conjecture: kappa stays 0.3-2 with no k^2 fall for any local
   start rule, so the tension stands. Try to beat it.
3. State how packets read the ten totals: a static mass's stretch 2U delta_ij comes from the energy species by trace
   reversal; shift and wave parts need moving/anisotropic re-linking.
4. Drop Test 2 reruns (frame dragging 1.003-1.007 and pair waves 0.988 are stored; cite).
5. Test 3 replaced: a mesh sourced by a superposed mass (does an expectation-sourced mesh signal?) and the cell-
   insertion map under a packet (does insertion heat?).
6. Composite stays 1D.

Pre-register; new work in /home/claude/sim_tenflow/; don't modify existing simulators; 2 cores; ~40 min compute.
