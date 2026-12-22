# Can precision merge work when both masses are quantum?

**Independent investigation · 22 December 2026 · [Repository snapshot aff1703](https://github.com/joshuawwbrown/qca-lapse-gravity/tree/aff170399518984ab27e037c6beaca72e66df163)**

## Three findings

1. **Two independent merge decisions can contradict each other.** In one test the heavier source required an entangling phase of 0.04121 radians during the hold. The lighter source required zero for the same pair. A single coherent two-body interaction cannot give both answers. Equal masses also fail in some asymmetric geometries.
2. **A restricted repair works.** Two endpoints can exchange threshold information, apply one phase and clear the message reversibly. If the source mixes its paths while the message is in flight, the same cleanup procedure leaves a record with probability ½. A moving, changing mesh still needs a way to preserve the old information.
3. **Vary the mass ratio at fixed mass product.** With the same trajectories, ordinary coherent Newtonian gravity predicts the same phase. Several repairs predict different phases. This is a more discriminating test than looking for gravity at one precision or separation. The 90° geometry supplies a useful independent null.

**Recommendation.** Keep [Open Problem 4](https://github.com/joshuawwbrown/qca-lapse-gravity/blob/aff170399518984ab27e037c6beaca72e66df163/OPEN_PROBLEMS.md) open. Treat [Rule 26](https://github.com/joshuawwbrown/qca-lapse-gravity/blob/aff170399518984ab27e037c6beaca72e66df163/RULES.md) as a hypothesis about when fields can share storage. An observable cutoff in the interaction requires a further dynamical law. Nothing here selects a physical word size or rules out the entire QCA.

## 1. Testing the existing prescription

### Reciprocal phase test · Derived and tested

The [upstream kernel](https://github.com/joshuawwbrown/qca-lapse-gravity/blob/aff170399518984ab27e037c6beaca72e66df163/sims/sim_dec20_B/b_kernel.py) gives the probe one of two fixed potentials. It averages them equally where their difference is strictly below ε. The explicit travelling update front there belongs to R5b. For R6a the merged potential is precomputed. My test extends that prescription to each mass sourcing the other. This extension is a proposed reading of the rule. The kernel does not already perform this calculation.

Let i and j label the two bodies' paths. Assume fixed, well-separated point packets in the weak field, a diagonal interaction, no residual mediator record, and positive phase rates for an attractive potential. Before merging, the pair phase rate is

$$
R_{ij}=Gm_A m_B/(\hbar r_{ij}).
$$

For each fixed B path, compare A's potential across its paths in units of $Gm_A/(c^2 r)$. Where the difference is below ε replace that column of R by its weighted average. Call this rate table X. Reverse the roles and use the rows to get Y. Each table describes the same pair once. Adding the two full rates would double-count the ordinary interaction.

B's conditional interference requires a common rate table H with $H_{ij}-X_{ij}$ independent of j. A's requires $H_{ij}-Y_{ij}$ independent of i. Hence, for any rectangle of paths,

$$
\Delta X=\Delta Y,\qquad
\Delta X=X_{00}+X_{11}-X_{01}-X_{10}.
$$

This condition is sufficient too. If every mixed difference vanishes for $X-Y$, then $X-Y$ is a row function plus a column function, as follows by subtracting a reference row and column. A local phase choice can absorb these functions. The test uses rates so an accidental equality modulo $2\pi$ at one observation time cannot conceal a mismatch.

**Example.** Both paths are parallel, split by 10 µm, with centers 33 µm apart. Take $m_A=10^{-14}$ kg, $m_B=5\times10^{-15}$ kg. The illustrative $\epsilon=2^{-127}=5.87747\times10^{-39}$ was chosen in earlier exploratory work to put a crossing nearby. It was fixed before this run.

| Quantity | A sourcing B | B sourcing A |
|---|---:|---:|
| Potential contrast at a receiving path | 9.6710 × 10⁻³⁹ | 4.8355 × 10⁻³⁹ |
| Decision | separate | merge |
| Required mixed rate | 0.082421 rad/s | 0 |
| Required mixed phase in 0.5 s | 0.041210 rad | 0 |

Any one rate misses at least one demand by half the gap or more. Multiplying by the receiving mass restores ordinary reciprocity before thresholding. It cannot undo a decision that erased only one direction. The 34 µm equal-mass case with A at transverse coordinates −5 and +5 µm and B at −1 and +4 µm also fails. The mismatch is 79.7% of the ordinary mixed rate.

**Numerical scope.** 32 of 150 finite-threshold cases failed. All 204 zero and infinite threshold controls passed. The cases were deliberately selected and include repeated weights, so the fraction cannot estimate prevalence. Of the 32 failures, 6 were parallel, 18 offset, 4 perpendicular and 4 in a three-path extension. All 36 bisector cases passed. Decimal recomputation differed by at most $2.90\times10^{-16}$ of the largest bare rate. The registered limit was $10^{-12}$. The test excludes the two directional demands under these assumptions. A field with its own memory, recoil or decoherence can change them.

**Files** · PAIR_PLAN.md, pair.py, phase_fractions.py, results/pair.json, results/fractions.json. The full table includes all path coordinates and weights. The extension uses independent fixed preparation probabilities. It makes no prescription for dynamically correlated weights.

### What the bit count measures · Derived and tested

The [upstream cost estimate](https://github.com/joshuawwbrown/qca-lapse-gravity/blob/aff170399518984ab27e037c6beaca72e66df163/sims/sim_dec20_B/b3_cost.py) computes $GM/(Rc^2)$ at a 1 µm source surface. For $10^{-14}$ kg this is $7.4262\times10^{-36}$ or 116.70 binary fractional bits on a unit scale. That can describe the onset of separate versions near the mass. It gives no sufficient condition for separation at the probe. At 33 µm the two relevant contrasts instead have $-\log_2|\Delta U|$ of 126.28 and 127.28. Even those numbers depend on the decision rule, field normalization, carry, path geometry and readout. A real evolution could transport phase information from elsewhere.

**Change to Rule 26 and Problem 8.** Separate a storage estimate near the surface, a contrast criterion at the receiver and a detectable joint correlation. Report each with its assumptions. Files include extra_controls.py and results/extra.txt.

## 2. Candidate improvements and their limits

### One shared interaction · Derived and tested

For fixed prior probability vectors p and q, remove the weighted row and column means from a table X and add its grand mean back. Write this operation as $C(X)$. The unique midpoint of the two requested interaction components minimizes the sum of their squared errors with product weights $p_iq_j$. For positive weights this follows by completing the square. Restore the ordinary expected local rates with

$$
H=R-C(R)+\tfrac12[C(X)+C(Y)].
$$

This preserves the conditional mean rates $Hq=Yq$ and $p^T H=p^T X$. At finite time, matching those averages does not ensure matching reduced density matrices. For the 33 µm example the midpoint gives 0.020605 rad during the hold. It changes both original demands. Exchange of the bodies, relabeling paths, duplicating a path with divided probability and the mean-rate checks passed within $4\times10^{-16}$ of the bare rate scale. A fixed-table remote-ancilla check gave distance below $2.1\times10^{-16}$. That last check tests linear algebra. The propagation test is separate below.

**Three paths.** Differences below ε do not define equivalence classes. For values 0, 0.75ε, 1.5ε both neighbors qualify while the endpoints fail. In the numerical extension I merged all paths only when the whole range was below ε. An arbitrarily low-weight distant alternative can then separate two previously merged paths. The extension is a diagnostic. A physical rule needs a definition of path support and grouping that survives changes of representation.

### Getting a weight from a quantum state · Derived and tested

An exact mean phase for every unknown input cannot be extracted deterministically from one source copy by a fixed linear quantum channel with a fixed ancillary state. Let p be the probability of source path 1. Give an independent probe the target state $(|0\rangle+e^{iAp}|1\rangle)/\sqrt{2}$, where A is the accumulated difference between the two possible **arm phase differences**. This assumes within-bin contributions survive, for example through a carry.

Consider equal mixtures of the orthogonal pair $\sqrt{1-r}|0\rangle+\sqrt r|1\rangle$ and $\sqrt r|0\rangle-\sqrt{1-r}|1\rangle$. Both $r=1/2$ and $r=1/4$ prepare the same density matrix $I/2$. The ideal mean rule nevertheless gives averaged probe fringe probabilities 1 and 0.853553 at $A=\pi$. A fixed channel must give one common average. By the triangle inequality its worst pure-input trace-distance error is at least 0.073223. Both branches were populated and merged throughout.

The control with an explicit classical weight record supplied in time matched the target within $1.67\times10^{-16}$. The additional record distinguishes the physical preparations. A nonlinear evolution of an unconditioned local state is another hypothesis requiring its own causal law. **This argument does not show that delayed Rule 26 already signals.** See [Simon, Bužek and Gisin](https://arxiv.org/abs/quant-ph/0102125) for the broader assumptions behind quantum-channel linearity. See WEIGHTS_NOTES.md, weights.py and results/weights.txt for the actual test.

### Reversible transport and timing · Tested

First, a fixed two-route circuit carried a path record by nearest-neighbor swaps and reversed the trip. With target phase 0.04 rad, omitting cleanup left one bit on the wire and reduced the endpoint entanglement measure, negativity, to numerical zero. Clearing the record recovered 0.00999933. The largest early trace distance in 36 circuits was below $2.23\times10^{-16}$. When routes have different lengths the **shortest** determines when a receiver can first detect the sender at its terminals. Waiting to use the phase does not hide a record that already arrived. See BUS_NOTES.md, bus.py and results/bus.txt.

Then I removed the externally supplied threshold decision in a symmetric parallel-path example. Each end has a local mass label and a path bit. Geometry and timing are prescribed. A four-bit message travels through registers on a fixed five-site chain.

1. B sends one bit saying whether its own field contrast clears ε.
2. A uses this bit and its local contrast to decide whether to write its path into the message. A always includes its mass label so B can apply the ordinary mean phase.
3. B applies one diagonal phase using its own labels and the received message.
4. The register goes back to A to undo A's writing, then back to B to clear the original bit.

The four traversals take 16 link hops per frame. A seven-frame schedule uses splits 0, 4, 8, 10, 8, 4, 0 µm and 0.1 s of assigned phase per frame. Hop ticks and physical time are separate inputs. For the rule requiring both fields to resolve, 31 of 36 distinct split and mass settings sent no path bit. Mass and threshold data still moved. Forcing the path bit to travel at every setting revealed perfectly distinguishable path records even where the connected phase vanished.

**Results.** The final map agreed with the prescribed diagonal gate within $6.94\times10^{-16}$ in amplitude. Residual occupation was zero with stable labels. No pre-arrival difference was detected, including 384 additional path-only comparisons of a receiver with its terminal. A deliberately instantaneous gate produced distance 0.021825. For superposed logical mass labels, dropping the common phase changed the ordinary endpoint negativity from 0.06367 to 0.00637. A term that is global at fixed masses need not be global on a larger state space.

**Failure.** Apply a Hadamard mixing the source paths while the message is away. The old message can no longer be erased by reversing the write with the current path. Nonempty probability was 0.5, falling to zero when the rotation was deferred. This failure is specific to this circuit. A reversible update could instead preserve the old label, with an explicit storage and timing cost.

**Scope.** This implements a finite protocol in a balanced symmetric geometry. It uses a common schedule, orthogonal labels, locally controlled gates and a known menu of masses. It does not calculate an unknown mean from an amplitude, evolve the T field, conserve a demonstrated field energy or track moving mesh coordinates. Files include EXCHANGE_PLAN.md, exchange.py, results/exchange.json and ADDENDUM.md.

### Motion and energy · Derived and tested

Use unit masses, longitudinal separation d and fixed transverse split 1. Write $z=1/d-1/\sqrt{d^2+1}$, $e=z(3)$ and $M=-(1/d+1/\sqrt{d^2+1})/2$. The two channel energies are $M\pm g(z)/2$. For a switch $g(z)=z w(z)$ a consistent force must include the derivative $w+zw'$. Gating the force by w alone corresponds to the different energy $\int w(z)\,dz$. A closed cycle can miss this difference, so the test compares open-path work and endpoint energies from d = 4 to 2.

Two bodies start at ±2 and move inward at 0.4 each. Velocity Verlet steps decrease from 0.01 to 0.00125 over dimensionless time 2. All cases crossed the threshold and preserved total longitudinal momentum. The pass limit was maximum drift ≤10⁻⁶ at the finest step and decreasing error under refinement.

| Contrast energy and force | Worst absolute energy drift at finest step | Result |
|---|---:|---|
| Ordinary interaction | 5.39 × 10⁻⁸ | Pass |
| Abrupt cutoff, no impulse at crossing | 8.55 × 10⁻³ | Fail |
| Smooth cutoff, force multiplied by switch only | 8.55 × 10⁻³ | Fail |
| Smooth cutoff, derivative of the full energy | 5.67 × 10⁻⁸ | Pass |
| Continuous $g=\max(z-e,0)$, ordinary fixed-step crossing | 1.90 × 10⁻⁶ | Fail |
| Same continuous law, split the time step at the crossing | 5.04 × 10⁻⁸ | Pass |

For the abrupt switch the missing jump is $e/2=0.00855278$ per channel. The cubic smoothstep from 0.5e to 1.5e gives the same integrated discrepancy if its derivative is omitted. Smoothing alone is insufficient. The continuous law sacrifices a constant part of the resolved contrast to remove the jump. Its derivative changes abruptly, which explains why locating the event matters.

These are separate classical longitudinal trajectories in a specified effective potential. No coherent packet, radiated energy or recoil of a changing mesh was simulated. An explicit impulse or field work could balance the abrupt rule. The result constrains how a candidate phase energy and force must be paired. See motion.py, results/motion.json and PAIR_PLAN.md.

### Recombining unlike meshes · Derived and tested

Map each parent interval I to common subintervals J by multiplying its amplitude by $\sqrt{|J|/|I|}$. Two differently refined four-cell grids then give overlap 1 for the same uniform wave. Matching cell indices instead gives 0.853553. The six-mode common refinement can be written using local binary changes of basis if a shared tree is supplied.

When subintervals accumulate phases $\phi_j$ the fraction of a parent's squared norm outside its original coarse mode is $1-|\sum_j p_j e^{i\phi_j}|^2$, where $p_j$ is the fractional length. In the stress case the parent carries half the total probability, with phases $\pm\pi/3$ on its halves. Projection drops 37.5% of total squared norm. Keeping the detail modes and reversing the history restores visibility 1. Projection followed by reversal gives conditional visibility 0.4.

**Change to Problem 4.** Equality of present fields does not establish that old phase records can be erased. Keep the difference modes until they are empty or coherently transferred. This construction assumes preidentified intervals. Its tree depth is not a physical propagation time. See MESH_NOTES.md, mesh.py and results/mesh.txt.

## 3. A discriminating experiment

### Change the mass ratio while holding the product fixed · Proposed and calculated

Use parallel transverse splits $s(t)$ and fixed center separation D. The ordinary four-path phase is

$$
\Phi_0=\frac{2Gm_A m_B}{\hbar}\int\left[\frac1D-\frac1{\sqrt{D^2+s(t)^2}}\right]dt.
$$

Compare a **balanced** pair with each mass $10^{-14}/\sqrt 2$ kg to an **unequal** pair of $10^{-14}$ and $5\times10^{-15}$ kg. Both products are $5\times10^{-29}$ kg². Use a 10 µm transverse split, 0.5 s hold and 20 ms linear ramps in and out. For the illustrative threshold, 33 µm gave the greatest minimum logarithmic distance from the decision boundary among 33, 34 and 35 µm with both balanced directions resolved and one unequal direction merged. The choice of 33 µm depends on the assumed ε.

Let a and b indicate whether each source contrast clears ε, and let u be the smaller of the two absolute contrasts. Multiply the ordinary instantaneous phase rate by the listed factor and integrate through the ramps. All entries below are **radians**, with perfect coherence assumed.

| Response | Factor | Balanced | Unequal |
|---|---|---:|---:|
| Coherent Newtonian reference | 1 | 0.042339 | 0.042339 |
| Both sources must resolve | ab | 0.041447 | 0 |
| Either source suffices | max(a,b) | 0.041447 | 0.041816 |
| Midpoint | (a+b)/2 | 0.041447 | 0.020908 |
| Continuous excess | max(1−ε/u, 0), zero at u=0 | 0.005809 | 0 |

The last four rows are alternative hypotheses. The current rule leaves that choice open. At ±1% independent errors in common split and center separation, the unequal midpoint range is 0.01992–0.02194 rad, separated from the ordinary 0.04038–0.04440 rad. The either-source result overlaps ordinary gravity. This tolerance exercise does not cover unequal trajectories, mass errors, packet widths or material effects. The hard alternatives also require an energy prescription at crossings.

**Readout.** Prepare equal path amplitudes and recombine both interferometers. Calibrate the local phases so the connected gate is $\exp(i\Phi Z_A Z_B/4)$. For path or mapped spin measurements form

$$
W=\langle XX\rangle-\langle YZ\rangle-\langle ZY\rangle.
$$

For a product state this is the dot product of one Bloch vector with an orthogonal transformation of the other. It is bounded above by 1, also for separable mixtures by convexity. Under independent equal local contrasts q, $W=q^2+2q\sin(\Phi/2)$. The ordinary example needs $q>0.97906$ to exceed 1. The unequal midpoint needs $q>0.98960$. At an illustrative dephasing rate of 0.1 per second, $q=e^{-0.054}$ and even ordinary gravity gives $W=0.938$.

With ideal q = 1 and equal independent accepted counts per setting, an excess of five signal-model standard errors requires $N=\lceil25\,2(1-f^2)/(2f)^2\rceil$ per setting for $f=\sin(\Phi/2)>0$. That gives 27,885 for ordinary gravity and 114,368 for the unequal midpoint. This estimates the cost of detecting a witness violation. Discriminating two models needs a separate power calculation with calibrated backgrounds, losses and joint uncertainties. A null witness alone would be inconclusive.

**Controls and decision.**

- Independently measure trajectories and coherence for each mass and duration. Randomize order, exchange the heavier side, repeat across D and include a no-split control. Calibrate spin readout and screen forces. A screen can change trajectories and add forces even when it suppresses electromagnetic coupling.
- Fit one ε and one response law on a training set. Fix them before predicting a new mass ratio, separation and orientation. A threshold that moves freely between settings has no predictive value.
- At the illustrated ε, observing the full unequal phase with controlled backgrounds and matching trajectories would disfavor the both-resolve and midpoint examples. A reproducible suppression following mass ratio across held-out distances would motivate a threshold law. Many other interactions can change phase or visibility.

The [QGEM white paper](https://arxiv.org/abs/2610.07422) discusses targets of 10⁻¹⁵–10⁻¹⁴ kg, 30–50 µm separation, 1–20 µm splitting and 0.1–1 s coherence. These are proposed capabilities. [Schut et al.](https://arxiv.org/abs/2307.15743) treat screening and trapping, [Schut and Mazumdar](https://arxiv.org/abs/2502.12474) scan geometries, and [Rizaldy et al.](https://arxiv.org/abs/2609.10697) discuss asymmetric decoherence. No priority claim is made for varying masses. The discriminant here is the fixed-product comparison for these specific merge laws.

**Files** · scan.py, results/scan.json, extra_controls.py and results/extra.txt. The seven-frame message test and this ramped experimental estimate use distinct trajectories and durations.

### The 90° split · Calculated control

Put A at (250,0) or (0,250) µm and B at opposite displacements of 15 µm along the normalized (1,−1) direction. With the unequal masses the ordinary mixed rate is 0.021462 rad/s. At the illustrative $2^{-129}$, A clears the threshold and B does not. Rotating B's split onto the (1,1) bisector gives zero mixed phase by symmetry, including the ordinary interaction. Individual local phases can survive. Recombine and measure both systems. An average kick alone does not certify entanglement.

The source span is 353.55 µm, demanding relative to the white paper's targets. Keep the angle as a geometry test. The 33 µm parallel arrangement is the closer match to that proposed equipment. See results/pair.txt, results/pair.json and results/extra.txt.

## 4. What to change next

**Proposed wording for Rule 26.** Branches may share a field representation only if the update preserves observable phases and stored information can be reversibly recovered or transferred. A physical suppression of branch-dependent forces needs a specified joint interaction, causal access to any classical weights used by that interaction, and an energy balance through each switch. The current static source–probe calculation tests a restricted case.

**Next acceptance test for Problem 4.** Route a moving coherent packet across a changing mesh while a message is in flight. Make the routing depend on local records, allow a path rotation before the return, and require the final field and message state to be demonstrably independent of which path was taken, or include their residual correlations in the predicted readout. Track the full work budget and compare early reduced states including the terminal cells. The tests here isolate these tasks. They do not solve them simultaneously.

**Limits and reproducibility.** No lattice fit has been extrapolated to SI scales. SI rates use the analytic weak-field expression with the rounded constants from [common.py](https://github.com/joshuawwbrown/qca-lapse-gravity/blob/aff170399518984ab27e037c6beaca72e66df163/sims/sim_dec21/common.py). The dimensionless trajectory, mesh and circuit tests provide no measured lattice-to-laboratory calibration. No replacement rule has been accepted against the project's full observational suite.

From contrib/gpt-6-precision-2026-12-22/ run `bash run_all.sh` with Python 3.12, NumPy and SciPy. The scripts are self-contained. The plans were written locally before their respective runs, with independent plan review and separate follow-up controls. They were not externally preregistered. The results folder preserves first text logs, frozen plans and run_notes.txt. The command regenerates the JSON tables and repeat logs cited above. Numerical success includes reproducing the reported physical failures.
