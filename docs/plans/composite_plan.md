# Plan L: does a bound composite fall like a single particle?

Open from /home/claude/sim_outflow/ (K4): the contact-phase bond used there was not a valid bond (inertia 1.10-1.30 x
energy even without gravity), so composite free fall was undemonstrated.

Rule under test: every phase a packet turns is slowed by f = exp(-U) where U is the packet's signed running total
(coin angle m f, hop f^2, stay-amplitude sleep). Gravity's equivalence principle requires the bound system's total
energy, INCLUDING binding (negative) energy and internal kinetic energy, to fall and to gravitate like rest mass.

Tests
1. Build a valid bound state first: two walkers in 1D (then 2D if cheap) bound by an interaction implemented as a
   phase/potential that is itself a "phase turned" and therefore slowed by f (consistent with the rule). Verify with
   gravity off: inertia equals total energy (centre-of-mass dispersion E_cm(P) = sqrt(M^2 + P^2) with M = rest +
   internal kinetic + binding) within 1e-3.
2. With gravity on (uniform U gradient): composite fall / single-particle fall = 1 within 1e-3 for several binding
   strengths (binding fractions up to ~10%) and internal excitations.
3. Ablations: interaction phase not slowed by f (expect excess fall = binding fraction, i.e. violation), interaction
   slowed by f^2 (expect opposite violation).
4. Report the implied Eotvos parameter for binding fractions typical of nuclei (~1e-3) vs MICROSCOPE bound ~1e-15
   (look up) - i.e. how exactly the rule must hold.
## Version 2 after Fable critique (overrides above; scratch in /home/claude/sim_composite/critique_scratch/)
1. Bond: contact phase only on opposite movers (RL, LR) in the same cell (Thirring-type current-current contact).
   K4 bond kept as a control (must fail the gravity-off inertia check).
2. Coupling scaling variants: unslowed phase per crossing (n = 0, predicted universal), slowed by f (n = 1, predicted
   R = 1 - s), f^2 (n = 2, R = 1 - 2s), s = -dlnE_b/dln(phi) ~ 2 x binding fraction.
3. Coin world (fractional-gate/coin clock) as primary. World A (staggered coin, f^2 hop): with its current hop no
   power works (scratch R(n=1) = 1.049, 1.013, 0.950 at m = 0.2, 0.1, 0.05); implement a stay-amplitude hop that keeps
   the mover label and test whether n = 2 per tick is universal there; otherwise report world A as incompatible.
4. Measure by band derivatives: R = (dE/dln f . E'') composite / free; one wave run as cross-check in the coin world.
5. Scan m = 0.2, 0.1, 0.05; box >= 7 decay lengths; two binding strengths (phi values) for an Eotvos-style difference.
6. Pre-registered: gravity off |inertia/energy - 1| <= 3e-3 at m = 0.1, shrinking with m; n = 0 R -> 1 (scratch 1.006,
   1.0045); n = 1, 2 as above (scratch 0.929/0.922, 0.858/0.846); residual exponent reported, not assumed.
7. Bounds: MICROSCOPE eta(Ti,Pt) = (-1.5 +/- 2.3 +/- 1.5)e-15 (arXiv:2209.15487); Ti-Pt binding-fraction difference
   ~8.5e-4 (recalled) -> violation per unit binding fraction <~ 3e-12; a 1e-3 simulation can only confirm the rule via
   the exact identity plus lattice-residual scaling. Lunar ranging constrains gravitational self-energy (not tested here).

New work in /home/claude/sim_composite/; don't modify existing simulators; pre-register; 2 cores; under ~30 min.
