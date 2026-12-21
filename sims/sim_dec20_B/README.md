# Test B: where does the gravity of a mass in superposition go?

Plan: `/home/claude/plans/round_dec20_plan.md`, section "Version 2 after Fable critique", plus the author's additions of
21 Dec (90-degree and three-way splits; superpositions of mass rather than place). Run `./run_all.sh` (about 1.5 minutes,
2 cores; needs gcc with OpenMP, numpy, scipy, matplotlib). The deliverable is `results/b5_table.txt`.

## Rules compared

| Rule | T (the field U) is sourced by |
|---|---|
| R0 | the classical record of random burns; each draw weakly measures the source (rule 22 of `REVIEW.md`, the current rule) |
| R1a / R1b | the mean over branches, conditioned on board postings / never conditioned |
| R2 | each branch separately: one T version per branch |
| R3 | R2, plus resolution at rate E_G / (hbar kappa) |
| R4 | a hidden place drawn at the split |
| R5a / R5b | the last resolved place; the change spreads instantly / at c from the posting |
| R6a / R6b | R2 with T at precision eps: versions equal within eps merge to their mean / to a sampled branch with a board entry |

## Files

| File | Purpose |
|---|---|
| `b_thresholds.py` | Pre-registration, written before any run (amended once before `b2_split.py` ran); log in `results/thresholds_written.txt`. |
| `kernel.c`, `b_lib.py`, `b_common.py` | C kernels (walk, moving field front, two-body walk), helpers, report helper. |
| `b_kernel.py` | The single kernel: one ring, one probe, a two-place source entangled with Alice's qubit, one joint state table; a rule is a map to U. |
| `b1_theater.py` | Signalling with recombination, visibility against which-path knowledge, entanglement of two masses. |
| `b2_split.py` | The split experiments: 1D two-body walk (180 degrees), 2D impulse model (180, 90, three-way), real numbers. |
| `b3_cost.py` | Gravitons, version bubble, T cost, 1D difference pulse, R6 linearity, mass/energy superpositions. |
| `b4_window.py` | R3 against data as a scan in (kappa, R0). |
| `b5_table.py` | The rule table, built from the JSON files. |
| `make_plots.py` | `plots/b_signal.png`, `b_split_maps.png`, `b_twobody.png`, `b_gie.png`, `b_window.png`. |
| `results/*_firstrun.*` | First-run outputs of `b1_theater.py` and `b2_split.py`, kept because post-hoc lines were added. |

## Results (numbers from `results/*.txt`)

| Rule | Signals? (shift of Bob's statistics at U0 = 0.01) | Entangles two masses? | Existing data |
|---|---|---|---|
| R0 | no (5e-16) | no | passes; conflict C1 of `REVIEW.md` open |
| R1a | yes: 3.9e-4 probe only (second order), 4.7e-3 with the place read (first order) | no | excluded by signalling |
| R1b | no | no | fails Page and Geilker |
| R2 | no (1e-16) | yes (0.309 in the toy; 0.078 for the Bose et al. numbers) | passes |
| R3 | no (9e-17) | only if kappa > 189 | kappa > 0.16 at R0 = 1e-10 m; R0 > 5.4e-11 m at kappa = 1 |
| R4 | yes: at least 0.207 over two angles (linear programme); 4.7e-3 with one weak probe | no | excluded by signalling |
| R5a | yes: 6.8e-3 (first order) | no | excluded by signalling |
| R5b | no outside the light cone | no | needs a resolution rule (R0 or R3) as well |
| R6a | no, if the merged mean follows postings at c (3.9e-5 if instantly) | only if eps < 7.4e-36 | passes with eps < 7.6e-21 and carry |
| R6b | no | no | fails interferometry (visibility 0) |

Split experiments (K = single-branch kick):

- 180 degrees: mean field gives no kick, the same as "superposed matter does not gravitate". R2 gives two spots at +-K,
  1.00 bit of entanglement once resolved; R3, R4, R0 give one of them per run.
- 90 degrees: mean field gives one spot at K/sqrt2 on the diagonal; "no gravity" gives none; the others two spots on the axes.
- Three-way, weights 0.3/0.4/0.3: mean field gives 0.4 K along the middle branch; R2 three spots, 1.57 bits.
- 1D two-body walk at U0 = 0.01: kick +-0.0607 rad/cell (1.70 momentum spreads), 2.03 bits, source visibility 0.32,
  momentum conserved to 2e-17 in each branch.
- Real numbers: K/sigma_p = 5e-6 for a QGEM pair with a test mass localised to 1 nm, so separate spots never appear in
  the laboratory; the rules differ there only through the phase G M m t/(hbar d) = 0.63 rad between delocalised masses.

Cost: the T bill is not doubled (reading of rule 20). Versions differ only by the split object's own field inside c t:
at most 7.4e-36 in U for a QGEM mass, against a clock precision of 7.6e-21. Mass superpositions (clock atom: 2.2e-11 of
the mass) separate no rules.

## Registered expectations that failed (36 of 40 held)

- Mine: R2 negativity equals the two-path estimate within 10%: it is 24% higher (each packet is also kicked).
- Mine: R3 negativity = exp(-lambda T) x R2: it falls faster (0.282 against 0.368 at lambda T = 1).
- Mine: two-body kick = frozen-source kick within 5%: 2.5% at the weakest field, 21% at U0 = 0.01.
- Mine: entanglement and visibility loss second order in U0: exponents 1.98 and 2.02, then 1.73 and 1.88.

## Limits

- 1D toy with a Lorentzian field in the coin angle; the source is a static two-place system except in the two-body walk.
- R0 is a four-epoch toy of rule 22 (one draw per place per epoch); the full burn engine of `sim_burns` was not rerun.
- The scaling of the Gran Sasso bound with kappa and the heating formula are mine / recalled, not from the papers.
- R5b's and R6a's pass on Page and Geilker rests on an argument (postings spread at c), not on a run.
- No experiment has measured the field sourced by a superposed mass (`plans/dec20_sources.md`).
