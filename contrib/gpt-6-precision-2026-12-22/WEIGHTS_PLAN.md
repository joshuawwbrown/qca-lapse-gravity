# Can a cell obtain an unknown branch weight from one quantum source?

## Scope and advance decisions

This plan was reviewed by a second investigator and written before the numerical run. It tests a necessary condition for a deterministic single-copy quantum operation implementing Rule 26. The existing additivity calculation in sims/sim_dec20_B/b3_cost.py tests summation of small classical contributions. Here the inputs are quantum states. No result is assumed about an arbitrary nonlinear dynamics, a field with a separate classical record, or a model supplied with preparation instructions.

The critic requested that the signal be specified as a phase difference across probe arms, since a spatially constant shift supplies only a global phase. The critic also requested explicit causal controls and a distinction between the channel obstruction and a theory with extra side information.

## Setup

Take a two-path source and let p be the probability of path 1. Use an independent two-arm probe in |+>. For each arm the two possible fields differ by less than ε. For example, the source-dependent change can be 0 on one arm and ε/2 on the other. Assume that these differences survive in an accumulator and that the arm phase responds linearly during a hold. Subtract the source-0 arm phase difference by a fixed reference rotation. The dimensionless relative phase of the probe for a mean field is then A p. Set A to π and π/3. These are test phases, with no assertion about attainable laboratory parameters. A model discarding every sub-bin difference makes a different prediction.

Use two fair ensembles. For r in {1/2, 1/4}, prepare either
`sqrt(1-r)|0> + sqrt(r)|1>` or `sqrt(r)|0> - sqrt(1-r)|1>`.
The actual p is r or 1−r respectively. Both paths are occupied in every pure state. No test crosses a merge threshold. The ensembles have identical density matrix I/2. A fixed channel acting on one source, the same probe and fixed ancillas must have identical average outputs. This includes any local measurement followed by feed-forward if its outcomes are properly averaged.

## Test vectors and decision criteria

1. Check ensemble equality and generate the same preparations by measuring one half of a Bell pair in the corresponding real basis. Check outcome weights 1/2 and reconstructed input states. Require trace-distance and probability errors ≤ 2e−15. A common past light cone and no distinct tag are assumed for the unlabelled channel test.
2. For each A, apply the target mean to each pure input separately. Measure the probe along the equatorial axis at azimuth A/2. The predicted difference in the probability of the plus outcome between ensembles is D = (1−cos(A/4))/2. Check D > 0.01 and agreement of this difference and the probe trace distance with D to 2e−15. The physical single-channel requirement is instead a difference ≤ 2e−15. Report failure separately from agreement with the formula. Record the unavoidable worst-case pure-input error lower bound D/2.
3. For the remote measurement setting test, leave all records outside the light cone unavailable. Compare the complete reduced source-plus-probe states for three controls. A density-based mean uses one p from the reduced source before conditioning, a controlled phase acts coherently by source path, and one fixed bin uses a constant midpoint. Require trace distance ≤ 2e−15 between choices for each control. Verify normalization and unitarity of the controlled phase and individual probe rotations to 2e−15. Show whether the coherent and fixed-bin controls reproduce every target pure-input response. Expect each to miss at least one by D/2 or more. The midpoint is a toy bin representative. It need not be the physical rounding rule.
4. For a correction using side information, transmit a classical tag containing the setting and outcome, or equivalently the prepared p. Withhold the tag before its causal arrival. After arrival apply a fixed rotation controlled by the local tag, starting a new probe hold. Require all tagged pure targets reproduced to 2e−15 and the same post-arrival D to 2e−15. Verify that the incoming classical-quantum ensembles have different density matrices when the tags are included. A post-arrival difference is ordinary communication. No physical mechanism creating a free tag from a single unknown state is assumed.

No statistics, fits, or extrapolations are used. Print full outcomes. Preserve the initial run and plan in results/weights* files. Disagreement with a physical requirement is an intended diagnostic and should be reported even if the numerical test behaves as predicted.
