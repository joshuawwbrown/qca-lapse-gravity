# Plan A: growing-substrate simulation (dark energy as cell creation)

## Goal
Test whether creating new cells at a steady (or slowly varying) net rate per cell, in a 3D network
with no grid, behaves like a cosmological constant from the inside, without breaking anything local.

## Model under test
- Substrate: N0 = 20,000 points, Poisson-scattered in a periodic 3D box; each linked to its k nearest
  neighbours (k chosen for mean degree about 12). Point positions are scaffolding only: used to decide
  locality when a cell is inserted. Every measurement uses graph (hop) distance.
- Growth rule (node splitting): each step, each cell splits with probability lambda. The new cell is
  placed at a small random offset from its parent; links in the neighbourhood (parent, its neighbours
  and their neighbours) are rebuilt as k-nearest-neighbour links, so mean degree stays constant.
- Variant: cell death at rate mu (cell removed, its neighbours relinked locally); only lambda - mu should matter.
- Variant: lambda varying slowly in time.

## Measurements
1. Expansion: hop distance between 200 tagged landmark pairs over time. Expect exponential growth at
   rate (lambda - mu)/3 per step (volume grows at lambda - mu).
2. Hubble law and isotropy: recession rate proportional to hop distance; no preferred direction.
3. Stays 3D: Hausdorff dimension from ball growth (cells within n hops) and spectral dimension from
   random-walk return probability, measured at start, middle, end. Expect about 3 throughout.
4. Bound vs unbound: packets with stored velocity (cells per tick) moving on the graph, with a simple
   Newtonian pull between two packets measured in hops. Compare (a) no velocity dilution and
   (b) dilute the stored velocity by the local insertion factor whenever a cell is inserted on the
   packet's path. Expect (a) bound orbits widen steadily (ruled out by lunar ranging), (b) bound pairs
   stay bound while unbound pairs recede. Cross-check with a continuum ODE version.
5. Evolving dark energy: map a time-varying net birth rate to H(z) and an effective w(z). Find the
   birth-rate history that reproduces the current DESI DR2 + CMB + supernova best fit (w0, wa) (look up
   the published values) and say how much the rate must change over cosmic time.
6. Scale: report the per-cell birth rate implied by today's expansion (about once per 5-6 billion years).

## Version 2 after Fable critique (overrides everything above where they conflict)
The critique (scripts in /home/claude/checks5/) found that kNN-in-a-box growth is 3D and expands by
construction, so it answers the question for us. The real open question is: can a coordinate-free,
local growth rule keep the network 3D, uniform and isotropic while it grows, so that creation alone
produces expansion? The plan is cut down to three parts.

### Part 1 (main): coordinate-free growth
- Main rule: a 3D triangulation grown by Pachner moves (1->4 insertion at a steady rate per cell, plus
  2<->3 flips accepted when they pull edge valence towards about 5). Implement in C.
  Prior warning: equilibrium random 3D triangulations show only crumpled or tree-like phases
  (Ambjorn, Jurkiewicz, Loll); this growth process may do the same. That would be a result, not a failure.
- Secondary rule for comparison: coordinate-free edge split (critique's version), and any simple
  variant you think has a better chance.
- Controls: (a) kNN scaffold with the child placed uniformly in the parent's kNN ball (calibration only);
  (b) fresh random resample at the same density; (c) no growth.
- Sizes: grow to at least 10^6 cells, ideally 2.5 x 10^6. Also a run where every cell splits once per
  generation, to separate shot noise from rule artefacts.
- Pass/fail thresholds, fixed before running:
  - hop distance between landmark pairs grows as (N/N0)^(1/3) within 10%;
  - Hausdorff dimension 3 +/- 0.2 throughout, and spectral dimension matching the static control
    measured in the same time window;
  - degree / valence distribution stationary (no runaway hubs);
  - isotropy: the six distances within landmark tetrads scale equally (within 10%);
  - long-link diagnostic: delete each edge, measure detour; no growth in long links.
- Birth plus death at the same net rate: report density fluctuations vs birth-only.

### Part 2: waves on a growing chain
1D chain where a splitting cell hands its amplitude to both halves. Measure wavenumber stretching
(expected 1/growth) and the fraction scattered per e-fold as a function of wavelength. This replaces
graph orbits (undefined on a graph).

### Part 3: cosmology as ODEs
- Bound pairs: reuse the round-4 ODE (with and without velocity dilution).
- The critique found that if only the dark-energy part of expansion is cell creation, matter must move
  through the cells at 0.36c at z = 1, 0.86c at z = 2 and 67c at z = 1100: impossible. So test the
  version where all expansion is cell creation, with a birth-rate history tracking H(t).
- Define the light rule (1 hop per tick), compute distance vs redshift in the model, and compare with
  standard LCDM and with DESI DR2 fits. Report the degeneracy honestly: which rate histories give the
  same H(z) (with dilution, only dHc/dt + Hc^2 is fixed). Drop the CMB.
- Correct item 6: per-cell birth interval today if all expansion is creation (about 4.8 Gyr per the
  critique), and how it changes over time.

## Deliverables
Scripts in /home/claude/sim_growth/, plots (distance vs time, dimension vs time, orbit tests,
rate history for DESI), and a short report with numbers.
