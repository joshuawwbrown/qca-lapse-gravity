# Plan D: random T burns drive gravity (chosen fix for gravity signalling)

## Decision (author)
Gravity follows the actual random T burns, not the shared average of unsettled copies, and each burn
posts a weak entry on the board that nudges the question's amplitude table (back-action).
Lazy settlement and per-branch gravity were rejected. Background: Fable's round in /home/claude/checks6/
(toy check: with burn record + amplitude update, Bob's statistics identical whether or not Alice settled,
difference 1e-17; noise without the update only slows the channel).

## Part 1: the noise window (analysis + small numerics)
- Formalise the rule: each copy's cell burns T in discrete random events at a rate set by energy x
  funding; gravity is sourced by the burn record; each burn is a weak measurement of "which branch",
  posted to the board, updating the amplitude table (Kraus operators / continuous weak measurement).
- Lower bound: minimum informative-burn rate that blocks signalling, from the decoherence-diffusion
  trade-off (noise >= g0 / sqrt(8 Gamma) per sqrt(Hz) form) - derive it for this rule.
- Upper bounds: (a) coherence already observed in large-molecule interferometry and the 16 ug
  mechanical cat state, cold-atom interferometers; (b) heating limits (e.g. collapse-model heating bounds,
  LISA Pathfinder / torsion-balance noise floors, underground X-ray limits as used against Diosi-Penrose);
  (c) precision gravity noise floors. Look up numbers; mark recalled ones.
- Output: the allowed window for the burn granularity and the blur length, or a statement that it is closed.

## Part 2: simulator test
Extend /home/claude/sim_quantum/ (do not break existing tests; rerun them):
- Add massive packets whose cells burn T randomly; add a "gravity meter" near one branch that reads the
  burn record with realistic finite resolution.
- Each burn posts a weak which-branch entry that updates the joint amplitude table.
- Tests: (1) Alice settles at a chosen time vs never settles: Bob's meter statistics (full distribution,
  not just mean) must be identical within errors; ablation without the amplitude update must show a
  difference. (2) Interference on Bob's side loses visibility exactly as the burn back-action predicts
  (this is the model's testable trade-off). (3) Existing quantum tests still pass for massless photons.
- Fix thresholds before running.

## Deliverables
Code in /home/claude/sim_burns/ (may import sim_quantum), plots, and a report in the reply.
