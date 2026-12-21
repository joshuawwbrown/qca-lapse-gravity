## Geometry thresholds (primary baselines)

| run | graph | T1 hop growth (ratio vs ideal) | T2 d_H (range) | T2 d_s (base -> final) | T3 degree (sd, max: cycle before -> final) | T4 tetrads (median rms) | T5 long links (D1, D2) | T6 ball-count cv (base -> final) |
|---|---|---|---|---|---|---|---|---|
| Rule 1, Poisson start pre-subdivided, levels 3 -> 9 (64x; 2.5e7 tetrahedra) | vertex | PASS (4.00 vs 4.00) | FAIL (3.11-3.20) | FAIL (3.27 -> 3.06) | PASS (sd 7.25 -> 7.00, max 146 -> 146) | PASS (0.000) | PASS (0.0%, 0.0%) | PASS (0.170 -> 0.220) |
| Rule 1, Poisson start pre-subdivided, levels 3 -> 9 (64x; 2.5e7 tetrahedra) | dual | FAIL (3.28 vs 4.00) | FAIL (3.37-3.93) | PASS (2.72 -> 2.84) | PASS (sd 0.00 -> 0.00, max 4 -> 4) | PASS (0.062) | PASS (0.0%, 0.0%) | PASS (0.177 -> 0.070) |
| Rule 1, Kuhn torus, levels 9 -> 18 (512x; 4.2e7 tetrahedra) | vertex | PASS (8.00 vs 8.00) | PASS (2.80-2.97) | PASS (3.09 -> 3.11) | PASS (sd 6.93 -> 6.93, max 26 -> 26) | PASS (0.000) | PASS (0.0%, 0.0%) | PASS (0.030 -> 0.025) |
| Rule 1, Kuhn torus, levels 9 -> 18 (512x; 4.2e7 tetrahedra) | dual | PASS (8.12 vs 8.00) | PASS (2.92-2.99) | PASS (2.85 -> 2.84) | PASS (sd 0.00 -> 0.00, max 4 -> 4) | PASS (0.056) | PASS (0.0%, 0.0%) | PASS (0.000 -> 0.000) |
| Rule 2 (red, Bey), Poisson start pre-subdivided, 2 red levels (64x; 3.1e6) | vertex | PASS (4.00 vs 4.00) | FAIL (2.88-3.41) | FAIL (3.44 -> 2.94) | FAIL (sd 6.05 -> 2.73, max 146 -> 146) | PASS (0.000) | PASS (0.0%, 0.0%) | FAIL (0.197 -> 0.340) |
| Rule 2 (red, Bey), Poisson start pre-subdivided, 2 red levels (64x; 3.1e6) | dual | FAIL (2.62 vs 4.00) | FAIL (3.02-3.43) | FAIL (2.44 -> 2.98) | PASS (sd 0.00 -> 0.00, max 4 -> 4) | PASS (0.064) | PASS (0.0%, 0.0%) | FAIL (0.090 -> 0.271) |
| Ablation: random refinement edge (no label), 64x | vertex | FAIL (1.23 vs 4.00) | FAIL (2.92-5.02) | FAIL (3.45 -> 3.93) | FAIL (sd 15.19 -> 17.05, max 347 -> 847) | PASS (0.082) | PASS (0.0%, 0.0%) | FAIL (0.196 -> 0.485) |
| Ablation: random refinement edge (no label), 64x | dual | FAIL (2.45 vs 4.00) | FAIL (3.04-3.62) | PASS (2.45 -> 2.49) | PASS (sd 0.00 -> 0.00, max 4 -> 4) | PASS (0.094) | FAIL (2.1%, 2.1%) | FAIL (0.091 -> 0.189) |
| Ablation: raw Delaunay start (no pre-subdivision), labels = global vertex order, 64x | vertex | FAIL (2.72 vs 4.00) | FAIL (2.86-3.62) | PASS (3.09 -> 3.22) | PASS (sd 7.87 -> 7.25, max 67 -> 68) | PASS (0.089) | FAIL (0.0%, 1.1%) | FAIL (0.112 -> 0.203) |
| Ablation: raw Delaunay start (no pre-subdivision), labels = global vertex order, 64x | dual | FAIL (3.46 vs 4.00) | FAIL (3.06-3.39) | PASS (2.93 -> 2.81) | PASS (sd 0.00 -> 0.00, max 4 -> 4) | PASS (0.088) | PASS (0.0%, 0.0%) | FAIL (0.085 -> 0.225) |
| Ablation: Plan A's Pachner rule (births + valence flips), 64x cells | vertex | FAIL (1.00 vs 4.00) | FAIL (3.13-4.57) | FAIL (3.13 -> 2.53) | FAIL (sd 8.28 -> 8.85, max 72 -> 143) | PASS (0.000) | FAIL (0.0%, 1.0%) | FAIL (0.066 -> 0.885) |
| Ablation: Plan A's Pachner rule (births + valence flips), 64x cells | dual | FAIL (1.43 vs 4.00) | FAIL (3.11-4.62) | FAIL (2.93 -> 2.10) | PASS (sd 0.00 -> 0.00, max 4 -> 4) | PASS (0.065) | PASS (0.0%, 0.0%) | FAIL (0.101 -> 0.540) |

## Per-cycle hop factors (mean landmark distance, each evaluated snapshot / the one before; ideal 2 per cycle of 8x)

- rule1_poisson (from_level0, vertex): L0 d=6.2, L3 d=12.4 (x1.977), L6 d=24.7 (x2.000), L9 d=49.4 (x2.000); T1 from this baseline: PASS (7.91 vs 8.00)
- rule1_poisson (from_level0, dual): L0 d=37.2, L3 d=59.8 (x1.609), L6 d=105.0 (x1.755), L9 d=195.3 (x1.860); T1 from this baseline: FAIL (5.32 vs 8.00)
- rule1_kuhn (from_level6, vertex): L6 d=5.1, L9 d=9.8 (x1.946), L12 d=19.7 (x2.000), L15 d=39.3 (x2.000), L18 d=78.7 (x2.000); T1 from this baseline: PASS (15.57 vs 16.00)
- rule1_kuhn (from_level6, dual): L6 d=22.5, L9 d=45.3 (x2.015), L12 d=90.9 (x2.009), L15 d=182.9 (x2.011), L18 d=366.4 (x2.003); T1 from this baseline: PASS (16.39 vs 16.00)
- rule2_poisson (primary, vertex): red0 d=6.2, red1 d=12.5 (x2.000), red2 d=25.0 (x2.000); T1 from this baseline: PASS (4.00 vs 4.00)
- rule2_poisson (primary, dual): red0 d=37.4, red1 d=57.6 (x1.540), red2 d=97.4 (x1.692); T1 from this baseline: FAIL (2.62 vs 4.00)
- abl_random (primary, vertex): 1x d=6.2, 8x d=6.9 (x1.105), 64x d=7.6 (x1.104); T1 from this baseline: FAIL (1.23 vs 4.00)
- abl_random (primary, dual): 1x d=37.2, 8x d=56.8 (x1.528), 64x d=90.0 (x1.585); T1 from this baseline: FAIL (2.45 vs 4.00)
- abl_rawdel (primary, vertex): L0 d=6.1, L3 d=8.7 (x1.428), L6 d=16.4 (x1.889); T1 from this baseline: FAIL (2.72 vs 4.00)
- abl_rawdel (primary, dual): L0 d=22.8, L3 d=42.6 (x1.873), L6 d=78.2 (x1.836); T1 from this baseline: FAIL (3.46 vs 4.00)
- abl_pachner (primary, vertex): j0 d=10.8, j3 d=10.8 (x0.998), j6 d=10.8 (x0.999); T1 from this baseline: FAIL (1.00 vs 4.00)
- abl_pachner (primary, dual): j0 d=38.4, j3 d=47.4 (x1.232), j6 d=54.8 (x1.157); T1 from this baseline: FAIL (1.43 vs 4.00)

## Hop spheres and wave fronts

| mesh | graph | hop sphere max/min, whitened (H1 <= 1.10) | wave A_raw | wave A_white (W1 <= 1.02) | sigma/a | read at R/a | speed (box/tick) |
|---|---|---|---|---|---|---|---|
| Rule 1 Kuhn L15 | vg | 1.732 FAIL | 1.0098 | 1.0103 PASS | 4.01 | 32.2 | 0.02340 |
| Rule 1 Kuhn L15 | dg | 1.265 FAIL | 1.0104 | 1.0103 PASS | 4.00 | 32.2 | 0.00735 |
| Rule 1 Kuhn L16 | vg | 1.431 FAIL | 1.0095 | 1.0097 PASS | 4.00 | 32.1 | 0.01849 |
| Rule 1 Kuhn L16 | dg | 1.161 FAIL | 1.0139 | 1.0141 PASS | 4.00 | 32.1 | 0.00581 |
| Rule 1 Kuhn L17 | vg | 1.431 FAIL | 1.0112 | 1.0112 PASS | 4.01 | 32.3 | 0.01351 |
| Rule 1 Kuhn L17 | dg | 1.195 FAIL | 1.0154 | 1.0154 PASS | 4.00 | 32.2 | 0.00450 |
| Rule 1 Kuhn L18 | vg | 1.732 FAIL | 1.0098 | 1.0103 PASS | 4.01 | 32.2 | 0.01170 |
| Rule 1 Kuhn L18 | dg | 1.254 FAIL | 1.0105 | 1.0105 PASS | 4.00 | 32.2 | 0.00368 |
| Rule 1 Kuhn L18, sigma2a | vg | - | 1.0421 | 1.0434 FAIL | 2.02 | 16.7 | 0.01134 |
| Rule 1 Kuhn L18, sigma8a | vg | - | 1.0043 | 1.0044 PASS | 8.01 | 64.1 | 0.01178 |
| Rule 1 Kuhn L18, sigma2a | dg | - | 1.0252 | 1.0254 FAIL | 2.00 | 16.2 | 0.00366 |
| Rule 1 Kuhn L18, sigma8a | dg | - | 1.0050 | 1.0049 PASS | 8.00 | 64.1 | 0.00368 |
| Rule 2 Kuhn, 5 red levels | vg | 1.414 FAIL | 1.9668 | 1.0154 PASS | 4.04 | 33.0 | 0.02292 |
| Rule 2 Kuhn, 5 red levels | dg | 1.301 FAIL | 1.9611 | 1.0054 PASS | 4.00 | 32.1 | 0.00880 |
| Control: cubic lattice | vg | 1.731 FAIL | 1.0149 | 1.0151 PASS | 4.02 | 32.2 | 0.57554 |
| Control: cubic, sigma 2 | vg | - | 1.0412 | 1.0419 FAIL | 2.00 | 16.5 | 0.56975 |
| Control: cubic, point source | vg | - | 1.4594 | 1.4637 FAIL | 0.00 | 32.2 | 0.44771 |
| Rule 1 Poisson L6, source 1 | vg | - | 2.7531 | 2.4628 FAIL | 4.03 | 24.5 | 0.00456 |
| Rule 1 Poisson L6, source 2 | vg | - | 2.1777 | 2.0089 FAIL | 4.03 | 24.3 | 0.00583 |
| Rule 1 Poisson L6, source 3 | vg | - | 1.8861 | 1.8663 FAIL | 4.01 | 24.3 | 0.00630 |
| Rule 1 Poisson L6, source 1 | dg | - | 2.5725 | 2.4267 FAIL | 4.00 | 24.2 | 0.00120 |
| Rule 1 Poisson L6, source 2 | dg | - | 2.2776 | 2.0675 FAIL | 4.00 | 24.0 | 0.00162 |
| Rule 1 Poisson L6, source 3 | dg | - | 2.0191 | 1.8951 FAIL | 4.00 | 24.1 | 0.00175 |
| Rule 1 Poisson L9, source 1 | vg | - | 3.2132 | 3.0511 FAIL | 4.07 | 32.6 | 0.00181 |
| Rule 1 Poisson L9, source 2 | vg | - | 4.1917 | 3.6607 FAIL | 4.03 | 32.4 | 0.00164 |
| Rule 1 Poisson L9, source 3 | vg | - | 3.1046 | 2.8629 FAIL | 4.02 | 32.3 | 0.00213 |
| Rule 1 Poisson L9, sigma 8a (read at 6 sigma) | vg | - | 2.8755 | 2.7175 FAIL | 8.01 | 48.5 | 0.00203 |
| Rule 1 Poisson L9, source 1 | dg | - | 4.4955 | 4.6563 FAIL | 4.01 | 32.1 | 0.00081 |
| Rule 1 Poisson L9, source 2 | dg | - | 3.1811 | 3.0872 FAIL | 4.00 | 32.1 | 0.00052 |
| Rule 1 Poisson L9, source 3 | dg | - | 3.2351 | 2.9594 FAIL | 4.00 | 32.0 | 0.00058 |
| Rule 1 Poisson L9, sigma 8a (read at 6 sigma) | dg | - | 2.6198 | 2.4740 FAIL | 8.00 | 48.1 | 0.00060 |

W3 (consecutive levels, Kuhn): vg_L15_to_L16: shear 1.0001, speed step 1.2656; vg_L16_to_L17: shear 1.0001, speed step 1.3686; vg_L17_to_L18: shear 1.0000, speed step 1.1547; dg_L15_to_L16: shear 1.0003, speed step 1.2655; dg_L16_to_L17: shear 1.0004, speed step 1.2917; dg_L17_to_L18: shear 1.0004, speed step 1.2236

## Clocks (staggered runs)

| variant | forced share | forced before own time | closure depth | gen spread | log2 N ripple | largest 1-tick N ratio | ticks holding 90% of splits | region cv (mid-period 6.5, 9.5, 12.5) | cross-generation faces (same) |
|---|---|---|---|---|---|---|---|---|---|
| A: inherited phase | 0.83 | 0.16 | 0 | 1 | 0.199 | 1.015 | 0.79 | 0.214, 0.264, 0.296 | 0.077, 0.051, 0.029 |
| A, constant schedule | 0.83 | 0.16 | 0 | 1 | 0.166 | 1.031 | 0.85 | 0.214, 0.264, 0.296 | 0.077, 0.051, 0.029 |
| B: second child +0.618 | 0.83 | 0.71 | 0 | 1 | 0.767 | 1.031 | 0.26 | 0.017, 0.012, 0.009 | 0.007, 0.009, 0.010 |
| B2: second child +0.1 | 0.83 | 0.78 | 0 | 1 | 0.511 | 1.029 | 0.56 | 0.114, 0.115, 0.106 | 0.060, 0.062, 0.062 |
| C: reset at birth | 0.83 | 0.06 | 0 | 1 | 0.981 | 1.910 | 0.01 | 0.003, 0.000, 0.000 | 0.000, 0.000, 0.000 |
| A on Poisson start | 0.83 | 0.56 | 1 | 1 | 0.397 | 1.031 | 0.64 | 0.141 | 0.064 |
| B on Poisson start | 0.83 | 0.80 | 0 | 1 | 0.700 | 1.061 | 0.24 | 0.009 | 0.003 |

## Post hoc: 20000-point random start, level 3

- level 0, vertex: d_H 3.07; slope by share of all cells inside the ball: 0.01: 3.36, 0.05: 3.34, 0.25: 3.07
- level 0, dual: d_H 3.22; slope by share of all cells inside the ball: 0.0001: 2.39, 0.001: 2.91, 0.01: 3.12, 0.05: 3.23, 0.25: 3.22
- level 3, vertex: d_H 3.28; slope by share of all cells inside the ball: 0.001: 2.96, 0.01: 3.40, 0.05: 3.38, 0.25: 3.28
- level 3, dual: d_H 3.31; slope by share of all cells inside the ball: 1e-05: 2.51, 0.0001: 2.98, 0.001: 3.39, 0.01: 3.45, 0.05: 3.39, 0.25: 3.31
- wave fronts (dg), A_raw at 4, 6, 8 sigma (radius in point spacings): 2.63 (2.7; rms 0.146), 1.91 (4.0; rms 0.124), 2.01 (5.3; rms 0.124); 1.90 (2.7; rms 0.117), 1.73 (4.0; rms 0.099), 1.78 (5.4; rms 0.079); 2.47 (2.7; rms 0.181), 2.51 (4.0; rms 0.154), 2.18 (5.3; rms 0.129)
- wave fronts (vg), A_raw at 4, 6, 8 sigma (radius in point spacings): 2.19 (2.7; rms 0.126), 2.03 (4.1; rms 0.113), 2.32 (5.3; rms 0.123); 1.91 (2.7; rms 0.111), 1.62 (4.0; rms 0.099), 1.66 (5.4; rms 0.087); 2.89 (2.7; rms 0.159), 2.24 (4.1; rms 0.126), 2.00 (5.4; rms 0.109)
