# Interesting findings (autonomous run, Dec 15)

1. (Critique of composite plan) A binding interaction in this model must NOT be slowed by the clock f: in 1D a contact
   coupling is dimensionless, so the universal rule is an unslowed phase per crossing. Slowing the bond by f (the
   "obvious" consistent choice) violates the equivalence principle at about 2x the binding fraction - ~12 orders of
   magnitude beyond MICROSCOPE (eta ~2.7e-15). Bonds must be opposite-mover (Thirring-type) contacts.
3. (Composite build, confirmed) Bound pairs fall like single particles only in the coin world with an unslowed bond
   phase per crossing; residual shrinks with lattice mass ~ m^0.9 (a Planck-size cell passes MICROSCOPE if nuclei
   behaved like the 1D toy). Slowed-by-f bond gives eta(Ti,Pt) ~ 1.8e-3, ~7e11 x MICROSCOPE. The staggered-coin
   light-bending rule (hop slowed by f^2 in amplitude) is incompatible with composite universality; a stay-amplitude
   go/wait flag did not rescue it. KEY TENSION: no rule in hand gives both full light bending and composite
   universality. Candidate resolution: put the second f (light bending's other half) into space itself - effective
   cell spacing / link length, i.e. the spatial part of the ten flow types - instead of slowing hops.
4. (Ten-flow critique) Any unitary rule where light hops one cell per tick conserves "slot flux", so slowing light in
   coordinates requires more slots: extra cells (a graded mesh) or extra internal states (which break composite
   bonds). Scratch 2D graded mesh: light bends in the right direction but loses ~1-2 of its beam per radian of bend
   at mesh dislocations; Earth in the Sun's field would be heated ~1e19 x kappa W vs ~47 TW geothermal, so kappa must
   be < ~5e-6. Being tested now.
5. (Graded-mesh build) Stretched-space-as-extra-cells works for bending and keeps 1D composite free fall
   (R = 1.004056, bending 4.001, Shapiro 2.004, perihelion 1.001), but beam loss at mesh splices is still far above the
   Earth-heating bound (kappa < 2.3e-6 with f^-2 cells; 47 +/- 2 TW geothermal confirmed). Best rule (16-column
   smooth splice) kappa 0.022 at q = 0.1, falling with wavelength. Mechanism: abrupt splices convert the wave into
   the walk's OTHER Dirac valleys (99% of the loss) - suggesting smoother splices could suppress it strongly
   (valleys are far apart in momentum). A mesh sourced by the mean mass signals (5e-3); per-branch mesh does not.
   Sudden cell insertion heats enormously; slow insertion helps as T^-4.5.
6. (Splice study) Smoothness kills inter-valley conversion exactly like a Fourier tail (Gaussian splice: 8.9e-3 at
   L = 8 to 1.6e-15 at L = 64), but the dominant loss is intra-valley reflection ~0.2-0.35 x q per start/radian,
   independent of splice shape, linear in wavenumber q down to q = 0.0125. So the Earth-heating bound is NOT reachable
   by smoothing; it is reachable by scale separation: real light has q ~ 1e-28 or smaller in Planck cells, giving
   kappa ~5e-29 for sunlight - IF the linear law holds over ~20 more decades and there is no q-independent floor
   (inter-valley slopes flatten at small q, so a floor is not excluded). A short raised-cosine splice (L = 12-16,
   reach 6-7 cells) suffices. Hops become short-range (not strictly one cell). Open crux: is there a floor?
7. (Floor test) RESOLVES the light-bending/composite tension in 2D. Analytic + numeric (q down to 1.2e-5, 23 decades
   bridged analytically): same-valley loss is exactly q/4 per mesh start (no floor; isotropic); valleys at X/M see each
   column start as a half flux tube and leave a TOPOLOGICAL FLOOR independent of wavelength; H valleys go as q^1/2, Y as
   q^3. Raised-cosine splices of 12-16 columns put the floor at 2.1e-8 and 7.9e-9 per start - 100-300x below the
   Earth-heating bound (2.3e-6). Shorter (8) or Gaussian splices exceed it. Novel model prediction: light crossing a
   gravitational field loses a tiny, wavelength-independent (achromatic) fraction ~1e-8 per radian of bending to the
   lattice's other valleys. Caveats: 2D, isolated starts, massive packets not computed.
8. (Massive floor test) Matter passes the Earth-heating bound with the same 110-290x margin (floor 2.1e-8 / 7.9e-9 per
   radian); no trapping or extra reflection of slow packets. NEW PROBLEM 1: lunar drag from the Sun's mesh gradient
   is only 1.9-5.1x below the lunar-ranging bound (post-hoc). NEW PROBLEM 2: the lattice's H valleys stay MASSLESS
   under the coin, so massive packets leak into massless excitations at seams: as nucleon "invisible decay" this gives
   lifetimes ~6e23-5e24 yr vs SNO+ limit 9.0e29 yr (arXiv:2205.06400) - fails by 1e5-1e6. This is the cellular
   version of the well-known lattice "fermion doubling" problem (Nielsen-Ninomiya); standard fix: give the doubler
   valleys a large mass (Wilson-type term) so they can't be excited at low energy.
9. (Wilson-type fix) A local unitary "gadget" (lazy x-shift + fixed rotation, rho = 0.3) gives doubler valleys H, X, M a
   gap of ~0.47 per tick; below the gap the H leak and the X/M floor vanish EXACTLY (sigma = 0 in all 81 runs), so
   proton stability is no longer limited by this channel and the topological light floor disappears too. Lunar drag
   margin goes from 1.9-5.1x to 1.7e16; Earth heating margin 9.5e17. Costs: Y valley still an exact massless-matching
   copy (needs a y-direction rule, which isn't unitary across seams yet); slight anisotropy for massive packets
   (cx/cy - 1 = 0.28 x mass); free-fall shift +0.564 m (2.8% at m = 0.05, falls with m); amplitude can move up to 4
   cells per tick while c = 2. Time-dependent mesh (cell insertion) could re-excite doublers: untested.
10. (Y gadget) All four doubler families now gapped: rewriting the lazy shift as bond swaps lets a y-gadget pass
   column-start seams unitarily (seam involution H, |H^2 - 1| <= 3e-15). Y-valley leak drops from 6.6e-8 to 7.7e-16
   (numerical floor), X/M/H <= 2e-19; the x-only anisotropy disappears (cone equal in 8 directions to 2e-7). 19/19
   pre-registered comparisons held. Remaining: frequency-domain tables and 1D regressions not redone with both
   gadgets; static mesh only.
2. (Same) The staggered-coin light-bending rule (rule A, hop ~ f^2) breaks composite universality: no power of f works,
   and the pass near m = 0.1 is accidental. If confirmed, C2's rule A needs a stay-amplitude hop that keeps the mover
   label.
11. (Dec 20, test A: clock precision; sim_dec20_A) If each packet's per-tick coin angle is a fixed-point number, rounding
   shows up as a staircase in clock rate vs height and particle-dependent free fall (eta 1.4e-4 at b = 14 -> 5.9e-8 at
   b = 28 in the toy; the lattice aliases the staircase so packets don't average it away). Bits of a radian needed per
   tick angle (Planck tick / 8e-28 m cell): rounded 159 / 134 (mm clock redshift), 124 / 98 (no cliff across 1 cm);
   with carry (error diffusion) the long-run rate is exact but neighbours ticking out of step lose overlap at
   0.163 eps^2 per tick (97% to |k| > pi/4) and heat at 0.349 eps^2: Earth heat needs 150 / 124 bits, a 70 s
   matter-wave hold 74 / 61. The U register needs ~67 bits for clocks, ~202 for single nucleons to add without carry.
   An integer "hop every N ticks" counter is not how the walk moves (dropped as a strawman).
12. (Dec 20, test B: gravity of a superposed mass; sim_dec20_B, table results/b5_table.txt) Ten rules compared in one 1D
   kernel. Signal (excluded): conditioned mean (3.9e-4, 4.7e-3 reading the place), hidden place (>= 0.207), settled-only
   instant (6.8e-3). Fails Page-Geilker: never-conditioned mean. Fails interferometry: merge-to-sampled-branch. Survive:
   R0 = rule 22 burn record (no gravity-mediated entanglement, GIE), R2 per-branch T (GIE yes, toy negativity 0.309;
   Bose numbers 0.078), R3 resolution (GIE only if kappa > 189), R6a precision merge (per-branch only where branch fields
   differ by more than eps; else one version holding the mean, updated from postings at c). KEY: R6a means a second T
   version is never stored for any lab object at clock precision (eps 7.6e-21); a 1e20 kg planetoid split by 1 m gets a
   second version within 3126 km. R6a predicts NO GIE for QGEM-type experiments unless T has >= ~117 bits (eps < 7.4e-36),
   while clocks need >= ~67 bits: a sharp prediction tying T precision to the BMV/QGEM outcome. Joshua's 90-degree
   split separates mean field (one spot at K/sqrt2 diagonal) from "no gravity" (180-degree mean = no kick); per-branch
   gives two axis spots (1 bit), three-way 0.3/0.4/0.3 gives 1.57 bits. Lab scale: K/sigma_p ~ 5e-6, so rules differ
   only via the 0.63 rad phase between delocalised masses. Builder's recommendation: R2+R6a working rule, R0 alternative.
13. (Dec 21, author decision) Joshua adopts the precision merge (R6a) as the working rule for gravity of superpositions;
   rule 22 (burn record) becomes the registered alternative. His framing: "could still run on a 256-bit processor".
   Word-size reading (my arithmetic from sim_dec20_A/results/a3_budget.json bounds): a 128-bit coin angle is allowed
   only with the carry rule and a tick of at least 2^21.5 Planck ticks (cell >= ~4.8e-29 m; LHAASO caps it at 8e-28 m):
   a 4-doubling window, testable by a ~17x tighter cell-size bound. Rounded 128 fails everywhere (needs 133.7 at the
   longest tick, atom-level angle). A 128-bit U register (>= 117) means gravity-mediated entanglement IS predicted;
   a U register of 67-116 bits predicts none. 256 bits passes everything with GIE present.
14. (Dec 21, C1 regressions with x+y gadgets; sim_dec20_C) 25/28 held. Free-fall shift a/(g c^2) = 1 + 0.5646 theta,
   isotropic to 3e-10; it is the walker's own cone speed c_eff/c - 1 = 0.282 theta (a Wilson-type k^2 mass), so a massive
   walker's LIMITING SPEED EXCEEDS LIGHT's: a nucleon by 5.4e-21 at a Planck tick vs Coleman-Glashow-type cosmic-ray bound
   ~1e-23 -> fails ~100x (unregistered arithmetic). eta(Ti,Pt) from the shift 9.3e-24 (Planck tick) to 4.6e-16 (8e-28 m).
   Gravimeter to 1.5e-5; Shapiro 2.0042, bending 4.0013, perihelion 1.0008 + 0.33 eps; seam scattering changes +0.2-1.5%
   with both gadgets. NEW CONCERN: bound pair with gadgets has (R - 1)/beta = -0.96 to -1.57 (binding fraction beta),
   not shrinking from theta 0.05 to 0.025 -> potential equivalence violation at the binding-fraction level (~1.6e-3 for
   Ti vs Pt if it held for nuclei). 1D, one bond placement, no clean ungapped control yet.
15. (D, moving one column start on the gapped mesh) Sudden move: h = 1.35, 99.5% above the doubler gap (excluded by ~1e31
   as before). Neither ramp rule tried keeps a rest state on the half-made mesh, so the state scatters throughout the ramp;
   the question "does slow insertion re-excite gapped doublers" is NOT answered. Needs a ramp with an exact rest state at
   every intermediate mesh (fractional splice + fractional gadget bonds).
16. (E, 3D census; sim_dec20_E) Two-component 3D walk has no rest gap. Four components needed. Sequential tick unusable
   (zero-energy points at k = +-pi/4, birefringence, 24 light doublers). PALINDROMIC tick (Sx C Sy C Sz C C Sz C Sy C Sx):
   no birefringence, cone spread second order. A "TWISTED" gadget (swap angle on the fifth anticommuting matrix) gaps
   doublers (0.142-0.150) with NO first-order speed shift (gamma -0.0104, same as no gadget) -> removes the free-fall shift
   and the faster-than-light limiting speed in the band. 3D recipe: four components + palindromic tick + twisted gadget.
   Light keeps alpha = 0.149 k^2 on axis. Untested in 3D: seams, composites, dynamics; the term is parity-odd. A fifth
   matrix doesn't exist in the 2-component 2D walk, so 2D can't use it.
17. (Dec 21, F1; sim_dec21) The bound pair's wrong fall under gadgets came from the plain contact bond, which puts
   weight ~0.205 on pairs with one negative-energy walker (ungapped 9e-6); no placement fixes it. A bond "Z_2" (the
   contact projected on the exact null space; range |r| <= 2, entangled two-walker vector) has weight 0 at theta = 0
   (6.1 theta^2 wilson, 4.7 theta^2 twisted) and gives |(R-1)/beta| = 1.69 theta^1.00 (wilson), 0.40 theta^1.04
   (twisted), like the ungapped control (theta^0.99). At nucleon theta: 1.9e-21..5.6e-20 at a Planck tick (need
   < 3.1e-12); at the 8e-28 m cell twisted passes by 4-8x, wilson misses by up to 1.3x. RULE CANDIDATE: bonds act on
   the gapped null-space contact (Z_2), not the bare contact.
   **Dec 22 correction.** The coefficients above were endpoint ratios to theta. At beta = 0.002 the anchored
   power laws are 1.623 theta^0.9959 (Wilson) and 0.582 theta^1.0395 (twisted). Extrapolations are unchanged.
18. (F2) Twisted gadget: no speed/free-fall shift at k = 0 (= ungapped to 9e-11); odd terms at k >> theta negligible
   at 1e20 eV (dv/c ~ 1e-29). BUT light's own lattice dispersion alpha k^2 (0.149 on axis) makes light slower than
   ultra-high-energy protons above 6.47e18 eV at a Planck tick -> vacuum-Cherenkov-type kinematics; observed 1e20 eV
   (and 2.44e20 eV Telescope Array) cosmic rays need tick <= 4.2e-3 (7.0e-4) Planck times, or alpha <= 2.6e-6 at a
   Planck tick. In 3D alpha depends on direction: +0.149 (100), -0.41 (110), -0.60 (111); positive on 11.6% of
   directions. This CLOSES the 128-bit window of finding 13 (needs tick >= 2^21.5 t_P) unless alpha is cancelled by a
   better stencil. Consequence: either sub-Planck ticks (~1/240 of a Planck time, bits +8: ~167 rounded / ~157 carry,
   still within 256) or an improved light stencil with alpha ~ 0. (Coleman-Glashow 1e-23 scale recalled.)
19. (F3) Birth rule: in 1D a new slot born EMPTY and linked as a "fractional cell" (the link reflection that keeps the
   rest state) is an isometry and cold: heat 0.26 T^-1.52 at rest + 5.9 q^2 T^-0.52, reaching the Earth-heating bound
   1.6e-31 after 7.6e19 ticks (4e59 available). Hot alternatives: empty+sudden 1.39, Y split 0.22, rule-26 split 0.10;
   copy is cold but not an isometry. 2D gapped mesh: cold at rest (1.0 T^-1.23) but matter crossing rows is still hot
   (h ~ 0.8-10 at q = 0.098; 0.34-1.17 at q = 0.0245). No 2D rule for moving matter yet.
