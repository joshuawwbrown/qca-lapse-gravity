# What information does a merged cell need?

**Derived and tested.** A single unknown source state cannot, through one fixed quantum channel, give an independent probe the exact phase of the branch-weighted mean on every pure input. A cell can implement these particular mean phases if it receives a classical record of the weights in time. The distinction matters even with both paths occupied in every preparation and every field difference below the merge threshold.

## What the calculation assumes

Take a source with two paths and let $p$ be the probability of path 1. A separate probe starts in an equal coherent superposition of its two arms. Let $A$ be the dimensionless change in the **difference** of probe arm phases when the source moves from path 0 to path 1. A spatially uniform shift supplies only a global phase. For this test the field change is zero on one probe arm and $\epsilon/2$ on the other. Both are below the merge threshold. A reference rotation removes the source-0 arm phase difference.

Suppose the fractional field survives in a carry register and a linear response accumulates the phase $Ap$ during the hold. The exact target is then

$$
|b(p)\rangle=(|0\rangle+e^{iAp}|1\rangle)/\sqrt 2.
$$

This is a toy test of the mean rule. No available mass, hold time or precision is inferred. Erasing every difference within a bin would change the target. The calculation concerns one source copy, the same fixed local ancilla and probe, no preparation labels, and a deterministic operation with all internal measurement outcomes properly averaged. The source can be consumed.

## A four-state test

For each $r$ in $\{1/2,1/4\}$ give equal probability to two preparations

$$
\sqrt{1-r}|0\rangle+\sqrt r |1\rangle,\qquad
\sqrt r |0\rangle-\sqrt{1-r}|1\rangle.
$$

These states are orthogonal within each pair. In each pair the equally weighted density matrix is $I/2$. The two actual values of $p$ are $r$ and $1-r$. A fixed channel must give identical averaged probe states for both pairs, by linearity and the partial trace. This is a necessary condition even if the implementation contains detectors and feedback.

Measure the probe with the projector onto $|b(1/2)\rangle$. On an individual target the probability of the plus outcome is $[1+\cos(A(p-1/2))]/2$. The target averages for the two ensembles differ by

$$
D=\frac{1-\cos(A/4)}2.
$$

Both target averages have Bloch vectors parallel to the chosen measurement axis. Their trace distance is exactly $D$. If the largest pure-input probe error of a channel is $e$ in trace distance, convexity bounds each average error by $e$. The channel produces one common averaged output, so the triangle inequality gives $D\leq 2e$. No preservation of source coherence was used.

| Phase contrast | Target fringe for $r=1/2$ | Target fringe for $r=1/4$ | Lower bound on worst pure-input error |
|---|---:|---:|---:|
| $\pi$ | 1 | 0.85355339 | 0.07322330 |
| $\pi/3$ | 1 | 0.98296291 | 0.00851854 |

## What the controls establish

The calculation also constructs both ensembles by projection of one half of a Bell pair. The tests distinguish what is locally available **before** a record arrives from what may be used **after** it arrives.

- Before arrival, the unconditioned density-based mean uses $p=1/2$ for both choices. The maximum difference in the joint source-probe states was $6.48\times10^{-16}$ or less in trace distance. There is no evidence of a signal here. Using a nonlinear function of the full density matrix is an extra dynamical postulate. The four-state test rules out its universal implementation as a fixed single-copy quantum operation.
- Coherent path control and a fixed midpoint bin also pass the pre-arrival check. The coherent channel correlates source and probe, and its reduced probe is a mixture of the endpoint responses. A fixed bin has no within-bin sensitivity. For $A=\pi$ their worst pure target errors were 0.5 and 0.38268343 respectively.
- With a classical weight register transmitted in time for a fresh probe hold, a fixed controlled rotation implements each requested target to within $1.67\times10^{-16}$. The tagged ensembles are perfectly distinguishable at input because their possible labels are disjoint. Their subsequent fringe difference is ordinary communication. The simulation schedules information availability by hand and does not simulate propagation through a growing mesh.

The nonzero $D$ would be a remote-setting effect if an instantaneous mechanism applied the pure-target rule to remote outcomes outside the light cone. Rule 26 calls for retarded postings. Its delayed version has **not** been shown here to permit faster-than-light signalling.

## Implication for Rule 26 and open problem 4

Separate the storage decision from the source of the branch probabilities. Specify whether a cell gets a causal classical description of the preparation, implements a quantum interaction with noise or correlations, uses a single representative per bin, or evolves by a new nonlinear law. A tag solves the tested phase problem only when the weights are genuinely supplied. Deriving and transporting those weights after arbitrary interactions, and treating branches that arrive or recombine before their records do, remain open. The earlier classical carry test in `sims/sim_dec20_B/b3_cost.py` addresses accumulation of small field contributions, a separate question.

The pre-run criteria are in `WEIGHTS_PLAN.md` and `results/weights_plan_as_registered.md`. The implementation is `weights.py` and the original numerical output is `results/weights_firstrun.txt`. No thresholds or test vectors were changed after the run. The FAIL lines record the physical requirements that the ideal unlabelled map and the two comparison channels cannot satisfy.
