# Can the path record go away?

**Tested.** A signal carried by local reversible gates can produce the desired two-path phase and leave every communication register empty. That result depends on transporting the path record back to its origin. It also assumes both endpoints know the schedule and the threshold decision in advance.

## The mechanism

In the resolved case a reversible gate entangles the source path i with an occupied register on route i. Adjacent swaps carry that register to B. Local gates at B apply opposite phase rotations depending on which route is occupied. Reverse the swaps and undo the launch operation. With Z eigenvalues zᵢ = (−1)ⁱ, this gives

$$ |ij⟩ |0_{wire}⟩ \longrightarrow e^{i\Phi z_i z_j/4} |ij⟩ |0_{wire}⟩. $$

For |++⟩, skipping the final operation leaves two orthogonal records. Ignoring the wire then gives a mixture of product states. The simulation found one bit of wire entropy and AB negativity at most 1.39 × 10⁻¹⁶. Clearing the record recovered negativity 0.00999933 at Φ = 0.04 and 0.5 at π. The final nonempty probability was zero. These circuits use 8 or 10 wire qubits and 12 or 16 link swaps. Returning the register still costs time when the final interaction looks like a single gate.

## Two failed hypotheses

- **The longer route sets the earliest possible detection.** Failed in all 12 unequal resolved cases. With routes of 2 and 4 links, the receiver can perfectly distinguish definite source paths at tick 2 by inspecting its local registers. B alone first responds at tick 4, and A responds to a change at B at tick 8. Reading the registers would disrupt coherence. The test calculates marginals without making that measurement.
- **One fixed mean works for an unknown weight.** Failed in all 9 mismatched cases. With source weight p = 0.23 and a preloaded p₀ = 0.5, B differs from the desired average-potential rotation by trace distance |sin((p−p₀)Φ/2)|. It ranges from 0.00539997 to 0.411514. Presetting 0.23 reduces the discrepancy to at most 6.21 × 10⁻¹⁷. This supplies the missing information externally.

The largest prearrival trace distance under the actual schedule was 2.23 × 10⁻¹⁶ or less, including entangled inputs and both directions. An instantaneous shortcut at Φ = 0.04 instead gave 0.0199987 before any transport. All 18 numerical checks passed across 36 circuits with 24 inputs each. The switch, weights and timings were fixed before either party chose an intervention.

**Implication for Rule 26 and Open Problem 4.** Keep transport, threshold selection and weighting separate. The circuit supplies an example of transport and reversible cleanup on a fixed graph. The changing graph, source dynamics, retarded posting, selection of the threshold, weight acquisition and field-energy accounting remain open. Entanglement alone cannot establish this communication scheme or a substrate word size.

[Plan](BUS_PLAN.md) · [Registration copy](results/bus_as_registered.txt) · [Code](bus.py) · [First run](results/bus_firstrun.txt) · Repeat with `bash run_all.sh`. The repeat matched the first output byte for byte. No amendments.
