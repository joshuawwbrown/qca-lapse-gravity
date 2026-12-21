# Round Dec 21: composites under the doubler gadget (F1), the twisted gadget at high momentum (F2), birth rules (F3)

Plan: `/home/claude/plans/round_dec21_plan.md`, section "Version 2 after Fable critique". Run `./run_all.sh` (7 minutes on
2 cores; gcc, numpy, scipy, mpmath, matplotlib). Every number below is in `results/*.txt`; nothing outside this folder is
imported or changed (`vendor/` holds unchanged copies of the Dec 20 mesh code).

## Files

| File | Purpose |
|---|---|
| `prereg_f1.py`, `prereg_f2.py`, `prereg_f3.py` | Pre-registrations, each stamped before its item ran (`results/prereg_*_written.txt`, copy as registered alongside). |
| `bandlib.py` | One-walker ticks, band projectors, bond vectors, exact two-walker bound-state condition (generalises the critique's `tmat.py` to any bond vector). |
| `f1_weights.py`, `f1_pair.py`, `f1_report.py` | F1: mixed-sign weights; pair rows on fixed-beta lines (two workers); tables, fits, checks. |
| `f2_band.py` | F2: 1D twisted band, 3D k-space (via `vendor/e_tick3d.py`), 60-digit evaluation at cosmic-ray momenta, tick bound. |
| `f3_ring.c`, `f3_ring.py` | F3 in 1D: C kernel for a ring with one new slot; birth contents, link rules, closed cycles, report. |
| `f3_mesh2d.py` | F3 on the 2D gapped mesh of item D (`vendor/d_ops.py`): registered ramp with four birth contents; fractional cell in 2D. |
| `make_plots.py` | `plots/f1_pair.png`, `f1_placements.png`, `f2_threshold.png`, `f3_birth.png`. |
| `results/run_notes.txt`, `*_firstrun.*` ... `*_fourthrun.*` | What was corrected or added after a run, and the earlier outputs. |

## F1. Is there a bond form with zero mixed-sign weight under a gadget? Yes, but not the contact

"Mixed-sign weight" = the bond vector's norm on pairs with one walker in the negative band (K = 0).

- Plain contact (ab, ba): 0.206 (wilson), 0.205 (twisted), 9.0e-6 without gadget. Critique reproduced; binding fractions match
  it to 5e-5 and the ring to 4e-11.
- Moving the contact inside the tick does not reach zero: 14 placements give 0.13 to 0.34, except three (after factors 4,
  10, 11) with a floor of 2.0e-3 to 2.5e-3 that does not fall with theta.
- An entangled two-walker vector does. At theta = 0 the same-sign projector is rational in e^{ip}, so the window |r| <= 2
  already holds exact null vectors (3 of them; none at |r| <= 1). **Z_2** = the contact projected on that null space: weight
  0 at theta = 0 (1e-18), 6.1 theta^2 (wilson) and 4.7 theta^2 (twisted) above. Its 5 x 4 amplitudes are in
  `f1_weights.txt` (W4).
- Free fall on fixed-beta lines (beta 0.002 and 0.01), theta = 0.1 to 1e-4:

  | bond | (R - 1)/beta at theta = 1e-4 | law |
  |---|---|---|
  | contact, c1_pair placement | -225 (wilson); twisted: -94 at beta 0.01, no solution over the K stencil at beta 0.002 | grows as theta falls |
  | contact between the shifts | -3.8, -4.0 | best 0.07 to 0.09 near 0.0125, then grows |
  | truncated same-sign S_16 | -0.042 | turns up below 3e-3 (weight floor 3.6e-5) |
  | **Z_2** | -1.69e-4 (wilson), -4.05e-5 (twisted) | theta^1.00, theta^1.04 |
  | positive-band projection | -0.024 | does not fall (beta runs with ln theta) |
  | same-sign projection at every K | -0.127 | weight part falls, inertia part does not |
  | ungapped control tick, contact | +2.5e-5 | theta^0.99 |

- Extrapolated with the measured power law: |(R-1)/beta| = 1.9e-21 to 5.6e-20 at a Planck tick (need < 3.1e-12: passes by
  7 orders or more); 3.8e-13 to 4.1e-12 at the 8e-28 m cell bound (twisted passes by 4 to 8, wilson misses by up to 1.3).
- K-odd term: zero for wilson (4.5e-15). Twisted with Z_2: v_odd = 3.2 theta beta.

Verdict: the plain contact is excluded with either gadget; a range-2 two-walker bond restores universality at the level of the
ungapped walk. Zero mixed weight must hold at K = 0 only.

## F2. Twisted gadget at cosmic-ray momenta: its own terms pass, light's alpha k^2 does not

- k = 0: cone speed and free-fall factor equal the ungapped tick's to 9e-11; no first-order shift (wilson: 0.281 theta at 1e-3).
- k >> theta (1D): E(k) - E(-k) = -0.64 to -0.66 theta k|k| for k >= 8 theta, so speeds differ by -+0.32 theta |k| between directions.
  3D palindromic + twisted: spin split 0.148 / 0.074 / 0.049 theta k^2 on (100)/(110)/(111) at k >> theta, no odd term.
- Doublers: lowest doubler energy 1.17 to 1.19 at rho = 0.3 (wilson 1.19 to 1.33).
- At 1e20 eV and a Planck tick (60-digit band): twisted-specific dv/c = 2.6e-29 (1D), 1.2e-29 (3D split). Negligible.
- Light: v/c - 1 = 0.149 k^2 on axis with either gadget. A proton's group speed passes soft light's at **6.47e18 eV** at a
  Planck tick (direct evaluation = formula to 0.01 %; the band's emission kinematics agree to 0.1 %). The plan's 7-9e18
  used sqrt(2 m E_Planck) in one place.
- Bound (vacuum-Cherenkov kinematics, protons): **tick <= 4.2e-3 t_Planck** for 1e20 eV, 7.0e-4 for the 2.44e20 eV
  Telescope Array event; iron 56 times weaker (0.235, 0.039). Equivalently alpha <= 2.6e-6 at a Planck tick.
- 3D direction map (added): alpha = +0.149 (100), -0.41 (110), -0.60 (111); alpha > 0 on 11.6 % of directions. The
  palindromic tick alone gives 0, -0.50, -0.67.

Caveats: the toy has no charge; this is kinematics with the standard coupling assumed; composition of the events is unknown.

## F3. Which birth rule keeps insertion under moving matter cold?

1D ring (16384 cells, theta 0.05, plane wave of momentum q), heat h per density at the new cell:

| slot holds | link | at rest | moving | isometry |
|---|---|---|---|---|
| empty | sudden | 1.39 | 1.35 to 1.39 | yes |
| copy of neighbour | sudden | 0 | 1.9 q^2 | no (norm x (1 + 1/N)) |
| Y split | sudden | 0.22 | 0.22 | yes |
| rule-26 split (a, -e, b) | sudden | 0.10 | 0.10 | yes |
| copy | registered ramp | 0 | grows with T (0.14 to 5.4 at q = 0.098, T = 4 to 1024) | no |
| empty | registered ramp | 0.11 at T = 1024 | worse | yes |
| **empty** | **fractional cell** | **0.26 T^-1.52** (closed cycle) | **+ 5.9 q^2 T^-0.52** | **yes** |

The fractional cell is the link reflection that keeps (1, ..., 1, g) at rest at every g (M4b's all-pass). It reaches
1.6e-31 after 7.6e19 ticks (4e59 available); the q-part is 3e-66 at q = 1e-28; a smaller coin angle is colder (theta^0.48).
The gadget helps: without it the law is 2.2 T^-1.29.

2D gapped mesh (64 x 64, both gadgets, one column start moved by one row):

- Registered ramp: critique reproduced (born full, q = 0.098: 1.26, 8.51, 21.60 cells at T = 16, 64, 256). Sudden births: empty
  1.00 cell (h 1.35), Y 0.17 (0.24), rule 26 0.10 (0.14).
- Fractional cell built for general seam blocks (`run_notes.txt`; rest state exact at every g to 1e-14). At rest it is cold:
  closed-cycle heat 1.0 T^-1.23 and the slot leaves empty (3.6e-16 at T = 1024) with variant 'levels'; 0.83 T^-1.18 with
  'angles'. The registered rule leaves 0.54 at T = 256 here (0.37 at T = 1024 in `sim_dec20_C/results/d_move.txt`).
- **Matter crossing the rows is still hot in 2D**: q = 0.098 gives h = 0.05, 0.04, 0.83, 0.95 ('angles') and 0.98, 0.74,
  8.1, 10.1 ('levels') at T = 16 to 1024; at q = 0.0245, T = 1024: 0.34 and 1.17.

## Registered expectations that failed

- F1: no placement below 0.02 (three sit at 0.002); S_n falling a decade per 4 cells (0.6 to 1.3 decades); S_16 weight and
  free fall as registered for the th = 0 rule (only the exact Z_n does it; Z_n was built after registration); below 3.1e-12
  at the cell bound (wilson Z_2: 3.4e-12 to 4.1e-12); twisted |v_odd| <= 0.5 beta (0.70 beta at theta 0.1).
- F2: the -0.66 and 0.15/0.075/0.049 coefficients within tolerance at k = 2.4 theta (they hold for k >= 8 theta); wilson 0.282
  and 0.5646 within tolerance at theta = 0.0125 (limits only as theta -> 0); twisted doubler energy within 2 % of wilson's
  (12.5 % at theta 0.05); the plan's 7-9e18 eV.
- F3: empty + sudden h >= 0.5 at q = 0.39 (0.39, stretch work); empty + registered ramp high share >= 0.1 at T = 1024 in 1D
  (0.003); rule ordering independent of the gadget (fractional cell 55 times hotter without); in 2D, high share <= 1e-3 at
  T = 256 (1.1e-3, 6.0e-3), slot empty at T >= 64 for 'angles' (4.3e-2), and "not worse when slower" for moving matter (both
  variants). My expectation that lifting the slot's level out of the low band would cure the last one was wrong.

## Limits and what is left

- F1 is 1D, two walkers, one tick, theta >= 1e-4; the th_N values are extrapolations over 8 to 16 decades. The Z_2 rule is
  defined at K = 0 and lifted to K != 0 by one symmetric choice; its projector is normalised per K (quasi-local, not a
  finite-depth gate). No 2D or 3D pair.
- theta_N at the cell bound is 1.90e-12 here (cell = c tick / 2); `c1_band.txt` and my F1 registration carried 9.51e-13.
- F2: 3D is k-space only. The Coleman-Glashow 1e-23 scale is recalled, not checked. Cosmic-ray energies were checked on the
  web (arXiv:2311.14231).
- F3: a 2D link path that is cold for matter crossing the rows is not found. Diagnostic: the slot's own state sits at
  E = 1.4 (wilson) or 1.2 (twisted) throughout the ramp in 1D; in 2D it sits in the low band at small g ('angles') or sweeps across it ('levels').
  Matter moving along the row in 2D, several starts, theta below 0.003, and the T-law beyond 1024 ticks are untested.
- Rule 26's split is hot (0.10 per density) in both settings; that bears on expansion births, which this round did not study.
