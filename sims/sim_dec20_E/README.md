# Item E: k-space census of four-component 3D walks

Plan: `/home/claude/plans/round_dec20_plan.md`, "Version 2 after Fable critique" (E2 and E3 were cut; no packet dynamics here).
Run `./run_all.sh` (about 1 minute; numpy, matplotlib).

| File | Purpose |
|---|---|
| `e_thresholds.py` | Pre-registration (stamp in `results/thresholds_written.txt`). Its checks print "[plan]" but are my own hand algebra, except E0. |
| `e_census.py` | Ticks T0 (sequential), T1, 'wilson' and 'twisted' gadgets, and the post-hoc palindromic order; `results/e_census.txt`, `.json`. |
| `make_plots.py` | `plots/e_gap_and_speed.png`, `plots/e_band_cut.png`. |
| `results/e_census_firstrun.*` | Output before the post-hoc palindromic section was added. |

## Results (6 of 14 registered comparisons held)

- Two components: zero energy at k_z = -th, no rest gap (critique confirmed).
- Four components, sequential order T0 = prod_d [S_d C S_d C]: rest energy 6 th exactly, c = 2 at th = 0. It fails otherwise:
  zero-energy points at k_d = +-pi/4 that the mass does not lift (2.2e-5 at th = 0.05), 24 doublers at 2 th, cone speed spread
  -1.2 th to +1.1 th with direction and spin, and light whose two spin states differ at first order in k along (1,1,1).
- Bond-swap gadgets on T0 (rho 0.3) leave a smallest |E| outside the box of 0.04 (wilson) and 0.005 (twisted), against 0.4 registered.
- Post hoc, palindromic order Sx C Sy C Sz C C Sz C Sy C Sx: no spin splitting (below 1e-10), cone spread 3.9e-5 at th = 0.003125
  (second order in th), no pi/4 points, doublers at 2 th until a gadget is added.
- Palindromic + 'wilson' gadget (swap angle on beta): gap 0.095 to 0.150, speed shift gamma = -0.43, free-fall shift -0.87 th.
- Palindromic + 'twisted' gadget (swap angle on the fifth anticommuting matrix): gap 0.142 to 0.150, gamma = -0.0104 at
  th = 0.003125, identical to the tick without gadget, so the gadget adds no first-order shift. Light: alpha = +0.149 on axis.

## Limits

- 48^3 grid (24^3 for the rho scan); gaps are grid minima. One gadget placement, rho = 0.3 for the main rows.
- The twisted term is parity-odd. Seams, composites, a moving mesh and any dynamics in 3D are untested.
- The palindromic rows carry no registered comparison.
