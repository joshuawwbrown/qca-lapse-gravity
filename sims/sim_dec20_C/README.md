# Items C1 and D: regressions with both doubler gadgets, and a moving column start

Plan: `/home/claude/plans/round_dec20_plan.md`, section "Version 2 after Fable critique". Run `./run_all.sh` (about 9 minutes on
2 cores; gcc, numpy, scipy, matplotlib). Tick under test: `Sy C Sy C G2y Sx C Sx C G2x`, rho = 0.3 for both bond-swap gadgets.

## Files

| File | Purpose |
|---|---|
| `c_thresholds.py` | Pre-registration (stamp in `results/thresholds_written.txt`; copy as registered in `results/`). Amendment 1 is a geometry change made before any run. |
| `c_lib.py`, `c1_band.py` | Band of the tick; identities, free-fall shift against theta and direction, limiting speed, light dispersion, eta arithmetic. |
| `walk2d.c`, `c_walk.py`, `c1_walk.py`, `c1_walk_report.py` | C kernel on a regular torus; packet free fall in four directions, gravimeter, 1D graded mesh (Shapiro, massive lag). |
| `c1_pair.py` | Bound pair with an unslowed contact bond (copied from `sim_wilson/w_1d.py`). |
| `c1_rays.py` | Light bending and perihelion with the gadget's term in the dispersion. |
| `c1_sigma.py`, `c1_sigma_report.py`, `y_mesh.py`, `y_gadget.py`, `f_tdlib.py`, `splice.c` | Packets through one column start (copies of the `sim_wilson_y` / `sim_floor` stack). |
| `d_ops.py`, `d_move.py` | Item D: two meshes on one slot set, tick as a list of factors, interpolated factors, quasi-energy windows. |
| `make_plots.py` | `plots/c_shift_vs_theta.png`, `c_fall_directions.png`, `c_pair.png`, `d_move.png`. |
| `results/*_firstrun.*`, `results/run_notes.txt` | First outputs kept where something was added afterwards, and what was changed. |

## Results (from `results/*.txt`)

C1, 25 of 28 registered comparisons held.

- On a line (k_y = 0) the tick with both gadgets is the x-gadget tick to 4e-16, and x and y are equivalent, so the earlier 1D
  results carry over.
- Free-fall factor a/(g c^2) = 1 + 0.5646 th for th from 0.1 to 1e-4, the same in 8 directions to 3e-10. Packets on a 768^2 torus
  follow the band rays to 3.6e-4 in four directions.
- The shift is the walker's own cone speed: c_eff/c - 1 = 0.282 th, and it persists at k up to 32 th (0.552 against 0.557).
  Light on axis becomes dispersive, v/2 - 1 = 0.149 k^2 (registered 0.015 to 0.06: failed).
- eta(Ti, Pt) arithmetic: 9.3e-24 at the Planck tick, 4.6e-16 at the 8e-28 m cell bound (margin 5.8 to MICROSCOPE).
- Gravimeter phase matches band theory to 1.5e-5; gadget shift +1.1e-5. The 1 % deficit against -E0 (f1 - f2) T is the packet's
  momentum spread (0.98941 without and 0.98942 with gadgets).
- Shapiro ratio 2.0042, light bending 4.0013, perihelion 1.0008 + 0.33 eps with eps = 0.557 th.
- Massive lag on the 1D mesh: 0.82 of the ray value with and without gadgets (registered 3 %: failed). Post hoc: 1e-4 of the packet
  is reflected; the part that passed gives 0.978 and 0.981.
- Bound pair: |R - 1| at most 0.0071, speed-shift ratio kappa 0.86 to 0.97. Post hoc: (R - 1)/beta is -0.96 to -1.57 and does not
  shrink from th 0.05 to 0.025. The code check missed by 4e-4 because the stored value used an unextrapolated second difference.
- One column start, five packets: same-valley scattering changes by +0.2 % to +1.5 %; nothing outside the G box above 3.4e-13.

D, 7 of 14 held.

- Sudden move under the rest state: one cell's worth of probability is excited, 99.5 % of it above |E| = 0.55, h = 1.35.
- Registered ramp rule: the high-energy share is still 0.58 at T = 1024 and the closed cycle leaves the cell full.
- Post-hoc rule 'flip': without gadgets the high-energy share falls as T^-4.8, but the doubler-valley share grows with T (3.0, 17.6,
  128.6); with gadgets the high-energy share grows (12.6, 37.1, 40.2).
- Neither rule keeps the rest state on the half-made mesh, so neither is an adiabatic insertion. Whether a slow move re-excites the
  gapped doublers is not answered.

## Limits

- Composite: 1D, one bond placement, binding fractions 0.1 to 0.5 %, two coin angles; the ungapped control in this tick is not clean.
- Sigma: five packets at q0 = 0.115 and 0.23, not the frequency-domain tables down to q = 1e-4.
- D: rest state only, one start, theta 0.025 to 0.1, two ramp rules, no rule with an exact rest state at every stage.
- The Coleman-Glashow comparison in `c1_band.txt` is unregistered arithmetic (bound 1 - c^2 < 1e-23, hep-ph/9812418).
