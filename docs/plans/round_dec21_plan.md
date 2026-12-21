# Round Dec 21 follow-up plan (three problems found in the Dec 20 round; findings 14-16)
Goal: decide whether the doubler fix is viable before writing the paper. Process: plan -> Fable critique -> V2 -> build.
New folder /home/claude/sim_dec21/. Don't modify existing simulators. 2 cores, ~90 min compute.

F1 Composite universality with the gadget (finding 14). In the setting of sim_dec20_C/c1_pair.py:
   (a) clean ungapped control on the same code path (sim_composite found R - 1 shrinking ~ m^0.9 without gadgets);
   (b) gadget on: (R-1)/beta vs binding strength (beta up to ~5-10%), theta (0.05, 0.025, 0.0125), two or three bond
       placements; decide whether (R-1)/beta -> 0 as theta -> 0 or stays O(1).
   (c) the mechanism: does the composite's inertial mass include the gadget's k^2 term differently from its
       gravitational coupling? Predict (R-1)/beta from band theory and compare.
   Register: if (R-1)/beta stays O(1) as theta -> 0, the x/y gadget is excluded for composites (MICROSCOPE).
F2 Twisted gadget (finding 16) in the lowest dimension where it exists. Build a four-component walk in 1D or 2D that
   carries a fifth anticommuting matrix (e.g. 1D/2D with 4 components), with the palindromic tick and the twisted swap:
   (a) limiting speed of a massive walker vs light (the FTL problem, 0.282 theta with the Wilson gadget);
   (b) free-fall shift; (c) doubler gaps; (d) composite (R-1)/beta as in F1; (e) seam passage on the graded mesh if
   cheap. Register: no first-order speed shift; (R-1)/beta -> 0.
F3 Adiabatic column-start move (finding 15): a ramp where every intermediate mesh has an exact rest state (fractional
   splice + fractional gadget bonds, or an interpolation of the walk operator that stays unitary and gapped), so the
   adiabatic theorem applies. Measure doubler share and irreversible heat vs ramp time T in a closed cycle; extract the
   T-law; Earth-heating arithmetic (h < 1.6e-31 per nucleon per half-year swing) with ungapped comparison.
Deliverables: results, README, run_all.sh, a verdict per item: is the twisted gadget the recipe for the paper.

## Version 2 after Fable critique (overrides; critique scratch /home/claude/sim_dec21_critique/, incl. tmat.py exact band-theory pair code)
Key critique facts: with either gadget the bound pair's contact state carries weight ~0.205 on pairs with one
negative-energy walker (quasi-energy 0), so (R-1)/beta runs -0.96 (theta 0.05) -> -2.76 (theta 0.001), heading to -3;
ungapped that weight is 9e-6. The twisted gadget does NOT rescue composites (same weight). Exact condition:
weight/E - 1 = -d beta / d ln theta at fixed Phi.
F1 (composites, decisive): use the exact band-theory (T-matrix) method down to theta = 1e-4. Search bond forms and
   placements (incl. bonds acting only within the positive-energy band, or between gadget-dressed modes) for ZERO
   mixed-sign weight with gadgets on. Fixed-beta lines (solve Phi(beta, theta)). Control on sim_composite's tick.
   Register: mixed-sign weight -> 0 and |(R-1)/beta| falling at least as theta^0.58 (Planck tick) .. theta^0.96 (cell
   bound) toward < 3.1e-12 at nucleon theta. Centred K differences; report any K-odd term.
F2 (twisted gadget, 1D two-component sigma_y version): (a) limiting speed, (b) free-fall shift, (c) doubler gaps,
   (d) composite weight -- including at k >> theta: E(k) - E(-k) = -0.66 theta k|k| found in 1D; 3D palindromic+twisted
   splits spin branches by 0.15/0.075/0.049 theta k^2 on (100)/(110)/(111). Quantify at cosmic-ray k: light's
   alpha k^2 (0.149) lets a proton outrun soft light above ~7-9e18 eV at a Planck tick (critique arithmetic) -> vacuum
   Cherenkov-type constraint from observed ~1e20 eV cosmic rays: derive the bound on tick length / alpha. No 2D build.
F3 (birth rule, replaces "adiabatic ramp"): the registered ramp already has an exact rest state (spare slot full),
   and slower is WORSE for moving states (row phase q = 0.098 gains 1.3, 8.5, 21.6 cells of excitation at T = 16,
   64, 256). So test what the new slot holds (empty, copied, isometric split as in review rule 26) for moving states
   against q and T; find a rule whose irreversible excitation falls with q (real q ~ 1e-28) and T.
Compute ~30-60 core-minutes.
