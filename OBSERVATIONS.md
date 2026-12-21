# Observational anchors used to test the model

Every rule is judged against real measurements. This list gives the number used and where it comes from. Where a
sim log marks a value "recalled" (not looked up when used), it is marked here too; re-checking those is a good first
task for a new contributor.

| Anchor | Value used | Source | Used for |
|---|---|---|---|
| Equivalence principle, Ti vs Pt | eta ~ 2.7e-15 (1 sigma combination around -1.5e-15) | MICROSCOPE final, PRL 129, 121102 (2022); arXiv:2209.15487 / 2209.15488 | composite free fall, gadget shifts, clock staircase |
| Gravitational redshift over 1 mm | fractional ~7.6e-21 per mm resolution (JILA) | Bothwell et al., arXiv:2109.12238 | bit budget, clock rules |
| Optical clocks | ~1e-18 to 1e-19 | Sr / Al+ clock literature (recalled) | bit budget |
| Time dilation at 10 m/s | resolved | Chou et al., Science 329, 1630 (2010) | per-tick cost rules |
| Light bending / Shapiro | gamma - 1 = (2.1 +- 2.3)e-5 | Cassini, Bertotti et al. 2003 | rules 16, 19 |
| Frame dragging | Lense-Thirring | Gravity Probe B, LAGEOS | rule 8 |
| Lunar laser ranging | orbit drift, Nordtvedt | LLR literature (recalled) | drag checks, rule 29 of review |
| Cell size | < 8e-28 m with dispersion coefficient 0.10-0.13; ~4e-28 m with the 3D tick's 0.60 | LHAASO, GRB 221009A | rule 11, bit budget |
| Earth's heat flow | 47 +- 2 TW | Davies & Davies, Solid Earth 1, 5 (2010) | seam scattering, insertion, carry heating |
| Invisible nucleon decay | tau > 9.0e29 yr | SNO+, arXiv:2205.06400 | doubler leaks |
| Limiting speed of matter vs light | ~1e-23 (order of magnitude, recalled) | Coleman & Glashow, arXiv:hep-ph/9812418 | gadget speed shift (rule 21) |
| Black-hole shadow (Sgr A*) | deviation -0.08 +- 0.09 | Event Horizon Telescope 2022 | rule 16 (U*) |
| Ringdown | GW250114 | LVK 2025 | open conflict C6 |
| Merger echoes | none significant | Uchikata et al. 2023 | rule 18 prediction |
| Stochastic GW background | LIGO O3 limits | LVK O3 | C1 |
| Dark energy evolution | 2.8-4.2 sigma hint (recalled) | DESI DR2 (2025) | growth (input, not prediction) |
| Gravity follows realised quantum outcomes | qualitative | Page & Geilker, PRL 47, 979 (1981) | rule 26 |
| Largest spatial superposition | Na clusters ~7,000 atoms, ~8 nm, 133 nm apart (~2.7e-22 kg, our arithmetic) | Nature, 21 Jan 2026 (via Scientific American) | rule 26, collapse windows |
| Diosi-Penrose collapse | R0 > 5.4e-11 m (parameter-free version excluded) | Donadi et al., Nature Physics 17, 74 (2021) | R3 option |
| Generalised Karolyhazy decoherence | excluded | Bortolotti et al., New J. Phys. 28, 064511 (2026) | R3 option |
| Gravity-mediated entanglement | not yet measured; proposals ~1e-14 kg, 10-100 um, ~2.5 s, phase ~0.63 rad | Bose et al. 2017; Marletto & Vedral 2017; reviews arXiv:2311.09218 | rule 26 prediction |
| Largest GHZ (cat) state | 120 superconducting qubits, fidelity 0.56 | arXiv:2510.09520 (IBM, 2025) | board capacity (open) |
| Matter-wave hold time | ~70 s (caesium) | atom-interferometry literature (recalled) | carry bit budget, tick jitter |
| Electron mass, Compton phase | 4.19e-23 rad per Planck tick | CODATA (computed) | bit budget |
