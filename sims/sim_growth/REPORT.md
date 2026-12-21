# Growing-substrate simulations: report

Plan: `/home/claude/plans/growth_plan.md`, "Version 2 after Fable critique". Every number below is copied
from a log in `out/` (named in each section). Thresholds were written to `thresholds.json` at 22:38 UTC,
before any run; the first growth run started at 22:49. One estimator fix was added at 22:43, before any
growth run was measured; it is recorded in the file (see "T5 estimator fix").

## Verdict

1. **Part 1.** No coordinate-free rule tried produces expansion. In the main Pachner rule the hop
   distance between original cells changed by -0.2% while the network grew 64-fold; a 3D network should
   give a factor 4. The network crumples: dimension estimates climb with size and hubs grow. Putting
   the new cell on a link, adding a degree term, thermal flips, and splitting every cell once per
   generation do not change this. Deaths make it worse. The edge-split rules fail too.
2. **Part 2.** On a growing chain a wave's wavenumber falls as 1/growth to within 0.3%, for a
   one-hop-per-tick rule and (to about 1%) for a hopping (Schrödinger-type) wave. The share scattered
   out of the wave falls as 1/wavelength. Two rules fail: halving the amplitude at a split, and a
   second-order wave equation in which both time levels are copied (runaway).
3. **Part 3.** If only the dark-energy part of expansion is creation, matter must move through the cells
   faster than light for every member of the allowed family. If all expansion is creation, matter sits
   still in its cells and light at one hop per tick reproduces the standard distance-redshift relation.
   That version fits DESI only because the birth-rate history is set equal to 3H(z); it predicts nothing
   about H(z). A constant birth rate is ruled out.

## Part 1: coordinate-free growth

Code: `part1/` (`pachner.c`, `gsplit.c`, `measure.c`, `knn_scaffold.py`, `fresh.py`, `init.py`,
`run_part1.py`, `analyse_part1.py`, `explore_variants.py`). Logs: `out/part1_analysis.log`,
`out/part1_table.md`, `out/explore.log`, `out/part1/*.jsonl`.

**Set-up.** Start: 20,000 Poisson points on a 3-torus; their periodic Delaunay triangulation (135,175
tetrahedra, mean degree 15.52) for the Pachner rules, their kNN graph (k = 10, mean degree 11.47) for
the others. Coordinates are discarded after the start for the Pachner and edge-split rules. A cell is a
vertex; links are edges; all distances are hop counts. Growth to 1.28 x 10^6 cells (64 N0), a snapshot
at each doubling. Seeds: points 1, Pachner 11, edge split 12, kNN scaffold 13, measurements 7, fresh
controls 101 + N.

- *Pachner main rule*: a random cell puts a new cell inside one of its tetrahedra (1->4). After each
  birth, 2<->3 flips are applied greedily while they lower the sum over edges of (valence - 5)^2. The
  start is relaxed the same way first (121,269 tetrahedra, mean degree 14.13). The engine keeps the
  complex a simplicial 3-manifold; a full consistency check (neighbour symmetry, edge valences, Euler
  characteristic 0, every vertex link a sphere) passed in test runs of every mode.
- *Variants*: every cell splits once per generation; births only; births and deaths 3:2 (death = merging
  a cell into a neighbour, link condition checked); and "birth cuts a link" (the new cell is put on a
  link, which is removed) with flips that also pull cell degree to 12. The last was picked as the
  best-chance variant from a 12-variant scan at 8 N0 (below).
- *Edge split* (the critique's G2 and G2e) on the plain kNN graph.
- *Controls*: (a) kNN scaffold with coordinates, child uniform in the parent's kNN ball; (b) fresh
  Poisson samples at the same N (Delaunay and kNN graphs); (c) no growth = the j = 0 row of each run.

**Pass/fail table** (thresholds T1-T5 in `thresholds.json`; "all" needs T1, T2 d_s, T3, T4, T5 and one of
the two d_H tests).

| Rule / control | final N | T1 hop growth (ratio vs ideal) | T2 d_H abs (range) | T2 d_H vs static | T2 d_s (start -> end) | T3 stationary (deg sd, max) | T4 isotropy (median rms) | T5 long links | all |
|---|---|---|---|---|---|---|---|---|---|
| Pachner: births + valence flips (main rule) | 1280000 | FAIL (1.00 vs 4.00) | FAIL (3.13-4.63) | FAIL (+1.51) | FAIL (3.13 -> 2.53) | FAIL (sd 3.42 -> 8.85, max 29 -> 143) | PASS (0.025) | FAIL (D1 0.0%, D2 1.1%) | FAIL |
| Pachner, every cell splits once per generation | 1280000 | FAIL (1.00 vs 4.00) | FAIL (3.13-4.63) | FAIL (+1.51) | FAIL (3.13 -> 2.89) | FAIL (sd 3.42 -> 9.82, max 29 -> 168) | PASS (0.031) | PASS (D1 0.0%, D2 0.8%) | FAIL |
| Pachner, births only (no flips) | 1280000 | FAIL (1.00 vs 4.00) | FAIL (3.06-4.45) | FAIL (+1.33) | FAIL (3.11 -> 2.64) | FAIL (sd 3.32 -> 10.72, max 31 -> 275) | PASS (0.000) | FAIL (D1 0.0%, D2 38.3%) | FAIL |
| Pachner variant: birth cuts a link, valence + degree flips | 1280000 | FAIL (1.10 vs 4.00) | FAIL (3.10-4.54) | FAIL (+1.42) | FAIL (3.11 -> 2.41) | FAIL (sd 2.90 -> 6.31, max 29 -> 160) | PASS (0.054) | PASS (D1 0.0%, D2 0.0%) | FAIL |
| Pachner, births and deaths 3:2 (to 16 N0) | 320000 | FAIL (0.37 vs 2.52) | FAIL (3.13-6.52) | FAIL (+3.34) | FAIL (3.13 -> 3.34) | FAIL (sd 3.42 -> 14.93, max 29 -> 335) | FAIL (0.134) | FAIL (D1 0.0%, D2 1.2%) | FAIL |
| Edge split (G2) | 1280000 | FAIL (1.09 vs 4.00) | FAIL (3.03-3.92) | FAIL (+0.84) | FAIL (2.90 -> 2.23) | FAIL (sd 1.50 -> 17.23, max 20 -> 787) | PASS (0.039) | PASS (D1 0.1%, D2 0.9%) | FAIL |
| Edge split, once per generation | 1280000 | FAIL (1.13 vs 4.00) | FAIL (3.03-3.77) | FAIL (+0.69) | FAIL (2.90 -> 2.46) | FAIL (sd 1.50 -> 18.23, max 20 -> 460) | PASS (0.050) | PASS (D1 0.1%, D2 0.6%) | FAIL |
| Edge split + degree cap (G2e) | 1280000 | FAIL (1.59 vs 4.00) | FAIL (3.03-4.58) | FAIL (+1.50) | FAIL (2.90 -> 1.76) | FAIL (sd 1.50 -> 3.58, max 20 -> 88) | PASS (0.085) | FAIL (D1 3.2%, D2 5.4%) | FAIL |
| Control (a): kNN scaffold, random births | 1322932 | FAIL (3.35 vs 4.04) | FAIL (3.03-3.29) | FAIL (+0.21) | FAIL (2.90 -> 2.51) | PASS (sd 1.50 -> 1.91, max 20 -> 26) | PASS (0.060) | PASS (D1 0.0%, D2 0.0%) | FAIL |
| Control (a): kNN scaffold, once per generation | 1280000 | FAIL (3.45 vs 4.00) | FAIL (3.03-3.21) | PASS (+0.13) | FAIL (2.90 -> 2.69) | PASS (sd 1.50 -> 1.74, max 20 -> 23) | PASS (0.050) | PASS (D1 0.0%, D2 0.0%) | FAIL |
| Control (a): kNN scaffold, births and deaths 3:2 | 1296831 | FAIL (3.13 vs 4.02) | FAIL (3.03-3.42) | FAIL (+0.34) | FAIL (2.90 -> 2.38) | PASS (sd 1.50 -> 2.02, max 20 -> 26) | PASS (0.068) | PASS (D1 0.0%, D2 0.0%) | FAIL |
| Control (b): fresh Poisson-Delaunay, no growth | 1280000 | PASS (3.68 vs 4.00) | PASS (3.08-3.13) | n/a | PASS (3.12 -> 3.12) | PASS (sd 3.32 -> 3.33, max 31 -> 35) | PASS (0.060) | PASS (D1 0.0%, D2 0.0%) | PASS |
| Control (b): fresh Poisson kNN, no growth | 1280000 | PASS (3.77 vs 4.00) | PASS (3.03-3.09) | n/a | PASS (2.90 -> 2.89) | PASS (sd 1.50 -> 1.49, max 20 -> 23) | PASS (0.041) | PASS (D1 0.0%, D2 0.0%) | PASS |

How to read it:

- **The estimators work.** Both fresh static controls pass every threshold at 1.28 x 10^6 cells. Their
  hop ratio sits 6-8% under the ideal 4.00 because hop distance has a constant offset at short range.
- **The scaffold control (a) fails T1 and the dimension tests.** Its hop ratio is 14-22% under the
  ideal and its spectral dimension falls from 2.90 to 2.4-2.7. Growth on a scaffold builds density
  contrast (excess count rms in 1/512 boxes: 0.045 at the start; at the end 0.18 with random births,
  0.14 with one split per generation, 0.32 with deaths), and the kNN graph of clustered points is less
  3D-like than a fresh sample. So kNN growth is not a clean calibration either; its failure is small next
  to that of the coordinate-free rules.
- **T4 passes for the Pachner rules are empty.** The six distances scale "equally" because none of them
  changed.

**What the main rule does.** At every doubling the landmark hop ratio is 0.997-0.998 (ideal 1.26 ->
4.00). Mean eccentricity of random cells goes 17.1 -> 21.7 while N grows 64-fold; the fresh Delaunay
control goes 16.7 -> 63.8. The ball-growth dimension rises steadily, 3.13, 3.32, 3.57, 3.88, 4.17, 4.40,
4.63, with no sign of levelling. Largest degree: 29, 44, 56, 72, 94, 121, 143. Edge valence stays tight
(mean 5.00, sd 1.11, max 11; 5.02 tetrahedra per cell), with 5.2 accepted flips per birth and 6 of
6,420,546 tetrahedra left with a lowering flip. On the dual graph (tetrahedra as cells) the hop ratio is
1.44 and the dimension 4.62. So the flips do hold valence near 5, and the network still crumples: new
cells pile up inside the old skeleton. This is the outcome the plan warned about. A likely mechanism,
not separately measured: a 1->4 birth never removes a link, and a greedy flip removes a link only when
its valence has fallen to 3, which a pull towards 5 prevents for old links.

**Shot noise is not the cause.** With every cell splitting once per generation the lineage counts are
exactly equal (region growth cv 0.000), and the result is the same: hop ratio 1.002, largest degree 168.

**Variant scan at 8 N0** (`out/explore.log`; static Delaunay control 1.90, ideal 2.00). Hop ratios:
main rule 0.998; with degree term 1.006; birth on a link without flips 1.025, with greedy flips 1.009,
with degree term weight 1: 1.045, weight 4: 1.065; thermal flips, six settings, 0.991-1.044. The best
(1.065) was run to full size: hop ratio 1.10, dimension 4.54, spectral dimension 2.41, largest degree
160 and still rising. With the degree term 19,388 of 8,424,425 tetrahedra still had a lowering flip at
the end, so that run is close to, not at, a local minimum.

**Edge split.** G2 grows hubs (largest degree 787) and long thin branches (eccentricity 126.7 against
83.9 for a static kNN graph) with hop ratio 1.09. With the degree cap (G2e) the hop ratio reaches 1.59,
the spectral dimension falls to 1.76 and the eccentricity is 149: tree-like.

**Births and deaths against births only** (same net growth).

| | pair-growth cv | ball-volume cv (V about 1000) | region growth cv (branching theory) | excess count rms |
|---|---|---|---|---|
| Pachner, births only, 16 N0 | 0.026 | 0.511 | 0.111 (0.107) | - |
| Pachner, births + deaths, 16 N0 | 0.172 | 1.090 | 0.212 (0.239) | - |
| kNN scaffold, births only, 64 N0 | 0.067 | 0.169 | 0.104 (0.104) | 0.182 |
| kNN scaffold, births + deaths, 64 N0 | 0.083 | 0.210 | 0.270 (0.279) | 0.321 |
| fresh kNN, no growth, 64 N0 | 0.057 | 0.070 | - | - |

Lineage noise is close to the branching-process value, 2 to 2.6 times larger with deaths. In the
Pachner rule deaths also collapse distances (hop ratio 0.37 at 16 N0, largest degree 335, dimension
estimate 6.5); 24,799 of 554,577 attempted deaths were refused by the link condition.

**T5 estimator fix.** In a triangulation the plain detour (D1) is always 2, so D2 (edge and common
neighbours removed) is the informative one. D2 is undefined when one end has no other neighbour, as for
a newborn cell inside a tetrahedron; those edges are counted as "enclosed" (10% in the main rule, 59%
without flips), not as long links. This was found on the static start graphs and fixed before any
growth run was measured.

## Part 2: waves on a growing chain

Code: `part2/` (`chain.c`, `run_part2.py`, `analyse_part2.py`, `crosscheck_leapfrog.py`). Logs:
`out/part2_analysis.log`, `out/part2_crosscheck.log`. Each cell splits with probability 10^-3 per tick
(also 10^-2 and 3 x 10^-4); two e-folds of growth; Gaussian packets at least 2048 cells wide; wavelengths
8 to 512 cells. "Scattered share" = share of the wave's norm outside +-50% of the expected wavenumber.

- **Stretching.** One hop per tick, copy rule: wavenumber x growth / start value after two e-folds is
  0.9973 +- 0.0018 (wavelength 32, 24 seeds) and 1.0011 +- 0.0020 (wavelength 128, 24 seeds). A single
  packet scatters by about 1% from the shot noise of its own splits. At wavelength 8 the ratio is 0.966.
- **Scattered share falls as 1/wavelength** (fitted exponent -1.00): 0.343, 0.194, 0.100, 0.050, 0.025,
  0.0125, 0.0062 for wavelengths 8 to 512 at growth e^2. It lies 7-10% below a formula with no free
  parameter: copying turns each start cell into a run of identical cells of random length, so the phase
  random-walks. Most of it arises in the first e-fold (wavelength 32: 0.073 after one, 0.100 after two).
  It does not depend on the split rate (0.100, 0.100, 0.102). Interpolating the new cell's value changes
  little (0.095 at wavelength 32).
- **Hopping wave** (unitary nearest-neighbour hopping, the critique's kind of wave; 2 seeds): the same
  scattered share (0.107 at wavelength 32), wavenumber ratio 0.987-0.996 for wavelengths 32-512, plus a backward share of 2.6%
  at wavelength 32, 0.7% at 128, 0.18% at 512.
- **Halving the amplitude at a split fails**: the scattered share grows by 13-16% per e-fold at every
  wavelength (0.29 after two e-folds at wavelength 512).
- **Second-order wave equation with both time levels copied fails.** With one hop per tick (c^2 = 1) the
  norm runs away: x 6-10 x 10^13 (wavelength 16) and x 1-2 x 10^11 (wavelength 256) by growth 7.3. An
  independent numpy version gives x 9 x 10^10 (wavelength 32, growth 7.5) and no growth without splits.
  With c^2 = 0.5 the coherent part grows by x 55 at growth 7.3 (a properly stretched wave: x 7.3) and
  59-76% is scattered at wavelength 256. So "light at one hop per tick" has to be a first-order
  transport rule.
- A brick-wall of even/odd hopping gates was tried and dropped: inserting a cell shifts the even/odd
  pattern of every cell to its right, so it is not a local rule.

## Part 3: cosmology as ODEs

Code: `part3/cosmo.py`. Log: `out/part3.log`. DESI DR2 numbers were read from arXiv:2503.14738 (Tables
IV and V). Reference LCDM: Omega_m = 0.30, H0 = 67.4, as in the critique.

- **Bound pairs** (round-4 ODE). Without velocity dilution an orbit widens at 2.0000 Hc. With all
  expansion as creation (Hc = H0) that is 1.38 x 10^-10 per year, 1800 times the lunar-ranging bound
  (7.6 x 10^-14 per year, as quoted in arXiv:1812.11181). With dilution the drift is -7.5 x 10^-6 Hc,
  i.e. zero at the integration's precision. Dilution is required.
- **Dark part only is creation.** The constant-rate solution (Hc = 0.837 H0) needs matter to move
  through the cells at 0.14c (z = 0.5), 0.36c (1), 0.86c (2), 1.35c (3), 66.8c (1100), reproducing the
  critique. With dilution only dHc/dt + Hc^2 is fixed, which leaves a one-parameter family. Across 522
  members the smallest worst-case speed is 12.4c (at z = 324). No member works.
- **All expansion is creation.** Birth rate per cell = 3H(t); comoving matter is at rest in its cells
  at every redshift, so the light-speed problem is gone. This needs the smooth background to exert no
  separate pull: with the Newtonian pull kept as well, a shell that starts comoving at z = 1100 is at
  half the radius of its cells by z = 235 and collapses before today. Gravity of the background has to
  act through the birth rate, and peculiar velocities must dilute.
- **Light rule.** One hop per tick, cells ahead splitting at rate H. Monte Carlo (2000 runs per source,
  H0 = 10^-4 per tick): arrival after 3609, 5524, 7332, 8129 ticks for sources at z = 0.5, 1, 2, 3
  (ODE: 3608, 5523, 7330, 8127). Two pulses emitted 1000 ticks apart arrive stretched by 1.5157 +- 0.0007,
  2.0325 +- 0.0012, 3.0407 +- 0.0022, 4.0130 +- 0.0034 (standard result for that pair: 1.5164, 2.0315,
  3.0419, 4.0155). Distance against redshift is therefore the standard one for whatever H(z) the birth
  rate gives.
- **DESI DR2 BAO** (13 numbers, overall scale fitted). Check of the script: an LCDM-shaped history
  fitted to BAO alone gives Omega_m = 0.2973 and h r_d = 101.55 Mpc (DESI: 0.2975 +- 0.0086, 101.54 +-
  0.73). Chi-squared: constant birth rate 15,225; rate linear in matter density (round 4) 231;
  LCDM-tracking 10.5; tracking the three DESI+CMB+supernova w0wa fits 9.6 (Pantheon+), 8.0 (Union3), 8.8
  (DESY5). A w0wa shape fitted freely to BAO alone gives 5.8 (4.7 lower for two more parameters).
- **Degeneracy, stated plainly.** With a separate pull and dilution, data fix only dHc/dt + Hc^2, and
  that version is excluded. With all expansion as creation there is no freedom left in the rate history,
  b(z) = 3H(z), but also no prediction: any H(z) can be matched. LCDM-tracking needs (birth rate)^2 =
  constant + a term proportional to matter density. The DESI fits need the constant part to vary: it
  peaks 7% (Pantheon+), 13% (DESY5) or 19% (Union3) above today's value near z = 0.35-0.44 and is 73-76%
  of today's at z = 2. In total birth rate that is at most 2.5-3.2% away from the reference
  LCDM-tracking history between z = 0 and 2.5.
- **Birth interval per cell**, 1/(3H): 4.84 Gyr today (4.83, 4.95, 4.88 Gyr for the three DESI fits);
  3.69 Gyr at z = 0.5; 2.75 at z = 1; 1.63 at z = 2; 0.60 at z = 5; 209 kyr at z = 1100; rising to
  5.78 Gyr in the far future. The round-4 value of 5.78 Gyr today belonged to the dark-part-only version.

## Not done, and limits

- **2.5 x 10^6 cells**: not run. All rules went to 1.28 x 10^6 (64 N0); the birth-and-death Pachner run
  stopped at 3.2 x 10^5. Reason: compute budget (roughly 55 minutes of process time used, on a machine
  shared with another job). The failures are factors of 2.5-4 in hop distance and are flat or worsening
  with size, so one more doubling would not change a verdict.
- **Fresh control at the size of the birth-and-death Pachner run** (3.2 x 10^5): not made; its
  dimension-vs-static entry uses the 8 N0 snapshot.
- **Deaths in the edge-split rule**: not done (the critique's rule has no death move).
- **Thermal flips** were only scanned at 8 N0 with six settings; no systematic search over temperature
  and flip rate. A regime that stays extended is not excluded by this work, only not found.
- **Isotropy** was tested only through landmark tetrads; no global direction test.
- **Supernova and CMB likelihoods**: not evaluated (CMB dropped by the plan). The supernova-containing
  w0wa parameters are DESI's published ones, checked here against BAO only.
- **Part 2 is one-dimensional**; waves on the grown 3D networks were not attempted, since none of those
  networks stayed 3D.
- The full pipeline was run piecewise during development; `run_all.sh` chains the same commands but was
  not executed end to end.
- Whether Part 3's "all creation" version is viable depends on Part 1: it assumes a flat 3D network, and
  no coordinate-free rule here supplies one.

## Files

- Code: `part1/`, `part2/`, `part3/`, `plotstyle.py`, `run_all.sh`.
- Thresholds: `thresholds.json`. Data and logs: `out/`.
- Plots (`plots/`): `part1_distance_vs_size.png`, `part1_dimension_vs_size.png`,
  `part1_max_degree_vs_size.png`, `part1_balls_and_spectral.png`, `part2_wave_on_chain.png`,
  `part3_rate_history.png`, `part3_distance_and_speed.png`, `part3_orbit_test.png`.
