# Can two graded meshes recombine?

**Tested and derived.** The same wave on two fixed 1D meshes can interfere correctly if both branches share a rule identifying subintervals. Compressing the evolved wave to the original coarse averages fails for a simple phase history. A reversible solution keeps the missing detail amplitudes until they can be cleared.

[Plan](MESH_PLAN.md) · [Registration copy](results/mesh_plan_as_registered.md) · [Code](mesh.py) · [First output](results/mesh_firstrun.txt)

## Why location matters

The earlier [mesh test](https://github.com/joshuawwbrown/qca-lapse-gravity/blob/aff170399518984ab27e037c6beaca72e66df163/sims/sim_tenflow/m4_signal.py) compares densities while retaining a record of the source position. Its overlap by array index is a diagnostic. For interference the two arrays must represent amplitudes in a common basis. In the new test both arrays have four cells. One refines the left half of a line, the other the right half. Pairing the same indices gives overlap 0.853553 for two identical uniform waves. Pairing by spatial support restores overlap 1.

Take cell $I$ to represent the normalized indicator of that interval. The amplitude on a subcell $J$ is then the original amplitude times $\sqrt{|J|/|I|}$. The sum of squared amplitudes is unchanged. One equal split combines the parent coefficient $a$ and a detail coefficient $b$ as $(a+b,a-b)/\sqrt{2}$. Starting with $b=0$ reproduces the width rule. Applying the inverse after evolution reveals the local difference that an average would drop. These are Haar basis changes.

## A phase history that survives remerging

Inside an originally unsplit cell, let $p_j$ be the fraction of its length occupied by subcell $j$. A phase $\phi_j$ applied there leaves coarse amplitude $a \sum_j p_j e^{i\phi_j}$. The squared norm in the omitted modes is exactly

$$
L_I=|a|^2\left(1-\left|\sum_j p_j e^{i\phi_j}\right|^2\right)
   =2|a|^2\sum_{j<k}p_jp_k[1-\cos(\phi_j-\phi_k)].
$$

If the phase is constant in that cell the loss vanishes. Start with a uniform wave and apply opposite phases $\pm\pi/3$ on the two equal quarters of the line inside each branch's unsplit half, zero elsewhere. That half carries probability $1/2$. The missing probability is $\tfrac12\sin^2(\pi/3)=3/8$ in either branch. This tests stored phase differences when the mesh aligns again. If the source field later agrees everywhere, that agreement alone does not clear the earlier phases.

| Equal-path readout | Bright | Dark | Bright given retention | Visibility |
|---|---:|---:|---:|---:|
| All six modes | 0.7500 | 0.2500 | 0.75 | 0.50 |
| Keep two half-interval averages | 0.5625 | 0.0625 | 0.90 | 0.80 |
| Reverse phase with all modes | 1 | 0 | 1 | 1 |
| Project first, then reverse phase | 0.4375 | 0.1875 | 0.70 | 0.40 |

The bright and dark probabilities are the squared norms of half the sum and difference of the two branch vectors. Projecting away details is a lossy diagnostic. Renormalizing only the retained events changes the fringe. An actual detector insensitive to some modes requires its own measurement model. Tracing out a physical record would preserve total probability.

## What passed and what failed

- **Failed** the lossless coarse-only hypothesis. The stress case lost 37.5% on both branches. Even with no phase applied, projecting arbitrary complex waves onto the two shared cells lost 30.7% and 91.9% for the two test inputs. Those inputs use the same vector on different meshes and represent different waves.
- **Passed** the reversible representation. A common refinement has six modes. Repacking onto two cells retains four detail coefficients. Each branch originally had four cells and needs two initially empty slots to reach the common space. The maximum amplitude error after a full inverse was below $4.6\times10^{-16}$. No matrix entry connected disjoint parent regions. Depth two counts binary splits on the tree. It says nothing about physical cell-hop time.
- **Passed** the fixed-encoding remote-basis control. After averaging over measurement outcomes on a remote qubit, the largest trace distance between the reduced path-plus-space states was below $8.1\times10^{-17}$. Selecting opposite Z outcomes instead gave distance 1. The remote choice never drove the encoding.

All registered numerical predictions passed at absolute tolerance $10^{-13}$. The code uses prescribed phases, fixed common interval labels and no additional external record distinguishing the meshes. This is a kinematic construction with no fitted parameters or scale extrapolation.

## Implications for Rule 26 and Open Problem 4

Track separately when field versions agree, when a coarser spatial basis suffices and when old phase records can be cleared. For this encoding, permit deletion of a detail slot only after checking that it is empty or coherently transferring its contents. The reversible basis change by itself saves no modes. Generating the correspondence from cell-local histories on a changing mesh, communicating branch controls causally, and accounting for energy during the switch remain open. A dynamical test should vary the phase profile, move a seam through a packet and compare full joint interference before and after the mesh returns.
