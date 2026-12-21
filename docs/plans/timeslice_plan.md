# Plan C: growth with built-in time slicing (fix round for Plan A)

## Why
Plan A's result (see /home/claude/sim_growth/REPORT.md if present, else the summary below): no local,
coordinate-free growth rule made space expand. Pachner moves, edge splits and their deterministic
"once per generation" versions all crumpled (hop distances flat at 1.00-1.6x vs 4x expected at 64x cells;
Hausdorff dimension up to 4.6; hubs up to 787 links). Random 3D triangulations are known to crumple;
causal dynamical triangulations (Ambjorn, Jurkiewicz, Loll) recovered extended geometry only by adding
a time foliation. The author's model has an oververse clock and cells with counters and inherited phases,
so time-sliced, deterministic growth is natural. The author wants growth to be deterministic (not
random), independent of local matter/compute, with each cell running a counter on oververse time with
a phase inherited from its parent.

## Candidate rules (all purely combinatorial: no coordinates used by the rule)
1. Newest-vertex bisection (Maubach / Stevenson style, as used in adaptive finite-element meshes):
   each tetrahedron carries a combinatorial label (tagged edge / vertex ordering); when its counter fires
   it bisects its refinement edge; neighbours sharing that edge bisect too (conforming closure).
   Known to keep a finite number of shape classes, so the mesh should not degenerate.
   Test both uniform (every cell, once per generation) and staggered (each cell's own phase counter).
2. Red refinement (edge-midpoint 1->8 subdivision) once per generation, with a conforming rule for
   staggered neighbours (red-green closure).
3. CDT-style: space as a sequence of 3D slices; each new slice is grown from the previous one with moves
   restricted to preserve the foliation; links only within a slice and to adjacent slices.
   Implement only if 1 and 2 leave the question open; it is the most work.
Start from a random (Delaunay of Poisson points) mesh so the result is not inherited from a regular grid;
the coordinates are used only to build the starting mesh, never by the growth rule.

## Measurements and thresholds (fix before running, as in Plan A)
- Hop distance between landmark pairs grows as (N/N0)^(1/3) within 10%.
- Hausdorff dimension 3 +/- 0.2 and spectral dimension matching a fresh static control.
- Degree/valence distribution stationary; no hubs.
- Isotropy via landmark tetrads (six distances scale equally within 10%) and, for rule 1, a check that
  refinement-edge labels don't imprint a preferred direction at large scale.
- Long-link diagnostic.
- Uniformity: density of cells per unit "volume" (ball counts) stays even; compare staggered vs uniform.
- Matter decoupling (cheap version): mark a compact cluster of cells as "bound"; growth must not depend
  on it (rule is matter-independent by design) - just confirm hop distances inside vs outside.
- Sizes: at least 64x growth (about 1e6 cells) in C; 2 CPU cores, no GPU.

## Version 2 after Fable critique (overrides the sections above where they conflict)
Critique checks: /home/claude/tsim/review_checks/.
1. Rule 1 (newest-vertex bisection) passes hop growth, dimension and degree by construction (children
   sit inside parents; finite shape classes is a theorem). Say so up front. Make the run able to fail by
   running ablations through the same pipeline: random refinement edge (no label), raw Delaunay start
   without pre-subdivision, and Plan A's Pachner rule.
2. Pre-subdivide the starting Delaunay mesh barycentrically (1->24, labels ordered vertex/edge/face/centre)
   before bisection; raw Delaunay does not stay conforming.
3. Isotropy is the real question. Inside one starting tetrahedron the refined mesh is a lattice cycling
   every 3 levels, with polyhedral hop spheres (max/min radius 1.23-1.73). Record the prediction now:
   hop-sphere anisotropy inside a grain will FAIL a <=1.10 threshold. Then run the physically relevant
   test: a first-order transport (light-like) rule on the refined mesh, and check whether long-wavelength
   wave fronts are round (anisotropy of front radius <=1.02) even though hop spheres are not. This is the
   decisive isotropy test: physics cares about waves, not hop counts.
4. Evaluate hop growth and degree every third level (one full cycle).
5. Measure both graphs: tetrahedra as cells and vertices as cells.
6. Clock: each cell runs an absolute oververse counter; children inherit the parent's phase plus a fixed
   offset; a split forced by a neighbour's closure keeps the forced cell's phase. Measure N per tick,
   forced-split share, cascade depth, generation spread, phase domains, and count variance in lineage
   regions over a period. Also run the "reset at birth" variant to show phase-locking.
7. The birth schedule is not constant (Part 3 ruled out a constant rate); geometry should not depend on
   the schedule, only smoothness does. Use a rate that falls over time in the staggered runs.
8. Drop the CDT option, the matter test and staggered red-green.
9. Sizes: (a) 300-1000 Poisson points, pre-subdivided, 8-9 levels; (b) a 162-tet Kuhn torus, 18 levels.
   About 4e7 tets each; keep under about 5e7 for memory. C for hot loops.
Optional if time allows: grain-boundary defects; note (don't build) rotating substitution tilings
(pinwheel in 2D is provably isotropic in edge-path distance; the 3D quaquaversal tiling is a candidate).

## Deliverables
Code in /home/claude/sim_timeslice/, plots in plots/, report; pass/fail table per rule vs threshold.
