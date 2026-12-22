# How work on this model is done (please follow it)

The model is a **predictive toy**, not a claim about reality. A rule earns its place by reproducing measured physics
in a simulation ("theater"), and the interesting rules are the ones that also predict something measurably different.

## The loop
1. **Guess.** The author forms a rule idea (often in words, from intuition). Translate it into a precise local rule.
2. **Plan.** Write what will be simulated, what would count as passing, and which real measurement decides it.
3. **Critique.** A second model reviews the plan before any code is run: physics errors, tests that can't
   discriminate, wrong bounds, scope.
4. **Pre-register.** Write the thresholds to a file BEFORE running (each sim has a `*_thresholds.py` and a
   `results/*as_registered*` copy). If a threshold was mis-set, record the amendment; never silently move it.
5. **Build and run.** Keep first-run outputs (`results/*_firstrun.*`) if anything is corrected afterwards, and say
   what changed in `results/run_notes.txt`. Every folder has `run_all.sh` that reproduces every number.
6. **Review.** Report plainly what failed. A failed guess gets the smallest rescue that passes, and the rescue is
   itself tested.
7. **Record.** Update `RULES.md`, `docs/findings_log.md` and the open problems.

## House rules for simulations
- Only norm-preserving local maps for amplitudes (an ablation that breaks this always fails something).
- No-signalling is checked for any rule that touches the quantum layer: Alice's choice must not move Bob's
  statistics (numerical floor ~1e-16).
- Every number in a report must come from a stored log. Mark recalled (not looked-up) values as such.
- Hot loops in C (gcc -O3); the reference machine had 2 CPU cores and no GPU.
- Don't modify an earlier sim folder; copy what you need into a new one.

## Scale bridging
Simulations use lattice masses theta ~ 0.01-0.3 and wavelengths of tens of cells. Real particles have theta ~ 1e-23
(electron, Planck tick) and wavelengths ~1e28 cells. Results are carried to real scales by fitted laws (e.g. loss = q/4
per seam). Each extrapolation states how many decades it bridges; an analytic derivation is preferred over a fit.
