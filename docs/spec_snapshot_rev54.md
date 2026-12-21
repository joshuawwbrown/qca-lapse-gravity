

# T-Substrate Model: Draft Spec
2026-12-11 · Joshua Brown

## The idea in brief
Space is an undetectable substrate of tiny computing cells, and every cell holds a stock of fuel, T, and spends it on each step. T flows in from outside space and spreads from cell to cell. Particles are data packets that hop at most one cell per step, which sets the speed of light. Matter is computation, and computation burns T.
Two effects should follow from that one rule:

**Time dilation.** Where T arrives more slowly, cells step less often, so clocks run slow.

**Gravity.** Cells near matter run lower on T and tick more slowly. Packets drift toward slower-ticking cells. T never touches the packets: they only feel the difference in tick rates around them.
The model is a thinking tool, not a claim about reality. Its test is whether these rules reproduce known physics when viewed from far above the cell scale.
**What counts as success.** The model is useful if simple cell rules reproduce relativity and gravity from below. It is more useful still if it differs from Einstein somewhere measurable. It does not need to model quantum electrodynamics: particles can stay simple tokens.
**Where relativity lives.** Inside a cell there is no relativity. Relativity is a large-scale property of how cells pass T, so it only appears when you zoom out. Particle physics happens at scales vastly larger than a cell, which is why QED still looks fully relativistic.

## Terms
 | 
Term | 
Meaning in the model
 | 
Cell | 
A node of the substrate. Not inside space; space is the pattern of cells and links. Has private state and memory of what its neighbours have sent it.
 | 
Link | 
A connection between two cells. Each cell talks only to its neighbours and knows nothing beyond them. No grid; the true layout is unknown.
 | 
T level | 
How much fuel a cell holds: a number between zero and a cap. Its precision is unknown, so it is modelled as a real number.
 | 
Tick | 
One local update of one cell. A cell ticks only when it has T to spend. Its tick rate is its local clock rate. There is no global clock.
 | 
Packet | 
A particle, treated as a data unit: its type, direction and movement timer. Owned by exactly one cell. Moving means handing ownership to a neighbour, not copying.
 | 
Movement timer | 
How many of its cell's ticks a packet waits before hopping. This is where velocity is stored. The shortest timer, one hop per tick, is light speed.
 | 
Inbox | 
The queue of packets and T a cell has received. It is processed on the cell's next tick, so a packet handed to an unfunded cell waits.
 | 
Event | 
Resolving two packets that end up in the same cell: a bounce, a merge or an emitted photon. Bigger events cost more T; the cost is mass-energy.
 | 
T speed | 
How fast T spreads between cells. A separate constant from light speed (see Open choices).
 | 
Source | 
T enters from outside space. Modelled as inflow at the edge of the simulated region.
 | 
Sink | 
Computation. Ticks and events spend T; passing T or packets along does not.

## Cell rules
Each funded cell runs the same short loop on every tick, using only its own state and its inbox. Cells tick in no fixed order.

**Read the inbox.** Take ownership of packets handed over by neighbours, and add any T they passed.

**Resolve events.** If two packets now share the cell, compute the outcome (bounce, merge, emit a photon). Hand the results to neighbours with new directions and timers.

**Count down timers.** Each packet's movement timer drops by one. At zero, the packet is handed to the next cell in its direction and its timer resets.

**Share T.** Pass some T to neighbours that have less, at the rate set by T speed.

**Apply the gravity rule.** The current best candidate is that each tick nudges packets in neighbouring cells away from this cell (see Candidate gravity rules).

**Spend T** for everything done this tick. Unfunded cells skip the loop and wait.
Three consequences fall out of the loop:

**Motion needs no event.** A lone packet just counts down its timer and hops. Velocity persists on its own.

**A hop needs both cells funded.** A handed-over packet sits in the receiving cell's inbox until that cell ticks. This is the rule that gave the full observed bending of starlight.

**T never touches packets.** Packets only feel how often the cells around them tick.

## Candidate gravity rules
Of the rules tested, one makes packets fall without T touching them: every time a cell ticks, it nudges packets in neighbouring cells away from itself. Faster-ticking cells nudge more often, so packets drift toward slower, T-poor cells.
Test setup: 1D line of cells, tick rate falling from 0.8 to 0.4 toward the "mass" side, 20,000 packets released at rest, 4,000 steps. Positive shift means falling toward the mass.
 | 
Rule | 
How it works | 
Result
 | 
Dwell | 
A packet jitters one cell each time its own cell ticks | 
Does not fall (shift −0.1 cells). Packets pile up in slow cells, but their average position never moves.
 | 
Receiver-paced | 
A hop lands only when the target cell ticks | 
Falls the wrong way (shift −4.7 cells), toward more T.
 | 
Neighbour push, random tick timing | 
Each neighbour tick adds a small velocity away from that neighbour | 
Falls and accelerates: +1.7, +6.2, +16.5 cells at 1,000, 2,000 and 4,000 steps. Random timing shakes packets, though: velocity spread 0.086 against a mean of 0.032.
 | 
Neighbour push, steady tick timing | 
Same, but each cell ticks at a steady rate set by its T level | 
Falls, but packets lose about half a nudge for every cell they cross: a drag that kills orbits. The apparent zero spread was an artifact (every packet followed one trajectory).
 | 
Wave refraction (reviewer's rule 1) | 
A packet is two amplitudes, mixed at the local tick rate | 
Falls. Three different masses fell at the same rate within 1.3% (reviewer's test).
**Why neighbour push is promising.** The nudge depends only on the neighbours' tick rates, never on the packet's type or mass, so slow particles fall at the same rate. At high speed this breaks down (see second review). It matches the "synchronization, not force" intuition. It also confirms that "don't send matter to a neighbour who hasn't sent you T" pushes matter the wrong way.
**Caveats.** So far it is Newtonian only. Cells must tick at steady rates, or packets heat up. Nudges are measured in the substrate's rest frame, so the hidden-frame risk remains. The nudge size per tick sets the strength of gravity, G.

## Crowding and black hole edges
Dense regions need two extra rules: one for overloaded inboxes, and a possible edge rule that lets black holes leak.
**Crowding.** A starved cell ticks rarely while neighbours keep handing it packets, so its inbox fills. The order it resolves them in is open: first come first served, by arrival direction, or merging everything into one larger packet. The merge option is the most natural fit for neutron stars and black holes.
**Edge rule (Hawking-style).** A latent rule: a cell next to a badly starved neighbour creates a pair of packets, one sent inward and one outward, paid from its own T. Horizons then leak, black holes slowly evaporate, and no region stays stuck forever.
The edge rule passes only if it matches Hawking's predictions: emission looks thermal, and gets hotter as the black hole shrinks (temperature falls as mass grows). For star-sized black holes this radiation is far too faint to observe. The jets seen from real black holes come from infalling matter, not from Hawking radiation.

## Two-layer model
T flow and data flow run as two separate systems, linked by three rules. T moves by its own loop, through empty cells too. Packets move by theirs.
**T layer.** Each cell holds T in whole units; one unit powers the smallest operation. Each link carries a T current. Level alone is not enough: to support waves rather than slow seepage, the layer needs both how much T is in each cell and how fast it is flowing along each link. T is poured in from outside and drained by cells that compute. Picture a thin, low-viscosity fluid, or a stack of round spheres, pulled down by gravity from a higher dimension. It may run shallow where many drains are open.
**Packet layer.** Packets as described in Cell rules: type, direction, movement timer, owned by one cell.
**Linking rules**

**Spending.** A cell burns T in proportion to the energy of what it holds. This includes a baseline internal vibration proportional to rest mass, so a packet always costs something to keep alive.

**Waiting.** A cell may not hand a packet to a neighbour with zero T. It waits until it can fund that neighbour, then hands over the T and the packet.

**Nudging.** Packets are nudged by the difference in their neighbours' T levels.
**Maximum density as a system property.** Inbox depth has no per-cell cap. It is limited by how much can arrive before the neighbours run dry and must wait. That limit should be calculable from the T inflow and sharing rates, and it sets a maximum density of matter. Zero-T cells then form a core: the jam the model has instead of an infinite singularity. The core sits well inside the horizon, which is where T runs too low for light to get out.
**Sphere option.** A T layer built as an elastic stack of spheres, rather than a liquid, can carry stretch-and-squeeze waves like gravitational waves. It may also carry extra kinds of waves that Einstein's theory does not have, which would need suppressing.

## Calibration targets
The numbers that pin down the T cost rule all agree: gravity follows total energy, and rest mass dominates. Figures are my own calculations or recalled from standard references.
 | 
Observation | 
Value | 
What it fixes in the model
 | 
Heat adds weight (E = mc²) | 
Earth heated by 1,000 K pulls about 1 part in 10¹¹ harder | 
T cost must grow with thermal energy, by exactly energy / c²
 | 
Heat vs rest energy per nucleon | 
4 × 10⁻¹¹ at room temperature; 2 × 10⁻⁶ in the Sun's core | 
Cold matter still gravitates almost fully, so the rest-mass baseline cost dominates
 | 
Where a proton's mass comes from | 
About 99% is the energy of quarks and gluons moving inside it | 
Supports "mass is mostly motion": the baseline cost can itself be internal activity
 | 
Composition doesn't change falling | 
Equivalence principle tested to about 1 part in 10¹⁵ | 
Cost must track energy, not the number or type of events
 | 
Black hole average density inside the horizon | 
10 solar masses: 1.8 × 10¹⁷ kg/m³ (nuclear density). Sgr A*: 10⁶ kg/m³. M87*: 0.4 kg/m³ (thinner than air) | 
Core density cannot be observed, since nothing comes out. The model's jam density must be at least nuclear.
 | 
Uniformly moving mass | 
Leaves no gravitational wake in Einstein's theory | 
The T layer must carry waves at c with almost no damping; a wake would mean a detectable medium
 | 
Orbiting pairs radiate | 
Binary pulsar orbit decay matches Einstein to about 0.2% | 
Fixes how strongly the T layer radiates
 | 
Hawking radiation | 
Not yet observed from a real black hole; seen only in lab analogues (sound in ultracold gases) | 
The edge rule can't be calibrated yet; it can only be checked against Hawking's formula

## What the rules must reproduce
Zoomed out, the model has to match these known results. Each row is a pass/fail test.
 | 
Known physics | 
Model mechanism | 
Pass condition
 | 
Light speed is a hard limit | 
One hop per funded step | 
Nothing, including signals in T, spreads faster than 1 hop/step
 | 
Same physics in every direction and at every steady speed (Lorentz invariance) | 
Random links, no grid | 
No measurable preferred direction at large scale
 | 
Moving clocks run slow by the factor √(1 − v²/c²) | 
Zigzag particle: fewer reversals at higher average speed | 
Reversal count per step matches that factor
 | 
Newtonian gravity: pull weakens with distance squared (in 3D) | 
Steady inward T current around a sink | 
Net T flux through a shell falls off as 1/r²
 | 
Clocks deeper in a gravity well run slow | 
Lower funding rate where T is depleted | 
Clock rate tracks the T deficit, even in an empty cavity inside a mass
 | 
Everything falls at the same rate (equivalence principle) | 
Neighbour push from differences in tick rate | 
A light particle and a busy, heavy one fall identically
 | 
Light bends twice as much as Newton predicts | 
Not yet addressed | 
Needs a mechanism that bends paths, not only clock rates
 | 
Changes in gravity travel at light speed (measured to about 1 part in 10¹⁵) | 
Tick rates update at light speed | 
A sudden new sink is felt elsewhere after exactly the light-travel delay

## Open choices
The biggest open choice is where T enters, because it decides whether gravity reaches across the universe or fades out.
 | 
Choice | 
Options | 
Current lean
 | 
Cell capacity | 
One event per cell, or many with stored velocities | 
One event. Simpler, and velocity becomes a pattern of hops, not stored data.
 | 
Where T enters | 
(a) From far away only, (b) a little into every cell | 
Test both. (a) gives gravity that reaches forever. (b) makes gravity fade beyond a set distance (see below).
 | 
How T is passed | 
Random neighbour, or keep heading | 
One cell per tick, so changes in gravity travel at light speed.
 | 
How links are made | 
Random points joined to near neighbours, or a self-rewiring network | 
Random points for the first simulations.
 | 
Dimensions | 
2D to start, then 3D | 
2D first: cheap and easy to watch.
**Why the source choice matters.** If every empty cell slowly refills itself at rate p, the T shortage around a mass is patched up locally. The pull then dies off beyond a distance set by how far T travels before a refill, roughly √(D/p), where D is how fast T spreads. A very small p gives a gravity that works normally up to an enormous distance and then weakens. That would be a real, testable departure from Einstein at cosmic scales.
**Also open, and deliberately not tied to T yet:**

**Cell layout.** The real layout may be irregular. Small-scale irregularity averages out and is probably invisible. Only large-scale patterns, or effects that grow with distance travelled, could ever show up.

**Cell creation.** New cells may or may not appear. If they do, they could explain cosmic expansion, whether caused by T flow, lack of T, or something else.

**Dark energy and dark matter.** Either could turn out to be side effects of the substrate, or of unrelated processes. They are candidates to test, not things the model must explain.
**T speed and cell capacity:**

**T speed** is its own constant. One constraint applies: changes in gravity are measured to travel at light speed, to about 1 part in 10¹⁵. Under neighbour push, tick rates must therefore update at light speed. The simplest choice is T spreading one cell per tick, the same as the fastest packet.

**Cell T capacity** has a cap whose size is unknown.

**Cell size** stays at one packet per cell, possibly far below the Planck length. The true smallest particles may lie below today's elementary particles.

**Coarse-graining.** Simulations can model groups of cells rather than single cells, as long as the large-scale results hold.

## Known risks
The two most likely ways the model fails are a hidden preferred frame leaking out, and heavy objects falling differently from light ones.

**Preferred frame.** The substrate has a rest frame: the frame where T arrives equally from all sides. That is allowed only if no experiment can ever detect it. Discrete substrates tend to leak tiny direction- or energy-dependent effects, and gamma-ray burst timing already rules those out down to the Planck scale.

**Moving clocks must slow symmetrically.** Each of two passing observers sees the other's clock run slow. A model with a real rest frame must show why neither observer can tell which one is "really" moving.

**Equivalence principle.** If arriving T nudges a particle once per arrival, a particle that burns more T may feel more nudges and fall faster. Real objects fall identically to about 1 part in 10¹⁵.

**Light bending.** Slowing clocks alone gives half the observed bending of starlight. Space itself must also behave as if stretched near mass.

**Energy bookkeeping.** Computation destroys T, so the model needs a steady supply from somewhere. How the source relates to ordinary energy conservation is undefined.

**Quantum behaviour.** Interference between possible paths is not yet in the rules. The checkerboard picture offers a route in 1D only.

## Simulation plan
Start with four small 2D experiments, each answering one row of the pass/fail table. Each runs in a browser and takes minutes.

**Vacuum.** Scatter about 20,000 random points, link near neighbours, feed T in. Check that T spreads evenly and the funding rate settles to a steady value with no preferred direction.

**One mass.** Add a cluster of always-busy cells. Measure the T shortage and the inward T current against distance. In 2D, the pull should fall off as 1/r.

**Clocks.** Place identical test clocks at several distances. Their tick rates should track the shortage, including one in an empty pocket inside a hollow mass.

**Falling.** Release a light particle and a busy one from the same spot. Both should fall toward the mass, at the same rate.
A fifth experiment, the moving zigzag clock, needs a 1D line of cells first. It tests whether the reversal count slows by exactly √(1 − v²/c²).

## Independent review (Fable 5.2)
The review found that the core idea survives, but three of the draft rules fail: the falling rule, how speed is set, and propagation at c. It backed most findings with small numerical checks. Where it disagrees with the sections above, the review takes priority.
 | 
Mechanism | 
Verdict | 
Why
 | 
Gravity as T flow | 
Fixable | 
A steady flow of T into a sink gives inverse-square pull in 3D. It is not the river model, though: that needs a different flow-speed profile.
 | 
Gravitational time dilation | 
Works at first order | 
Clock rate proportional to T level fails Mercury's orbit (7/6 of GR's perihelion shift). Making clock rate an exponential of the T shortage gives GR's value.
 | 
Moving clocks (zigzag) | 
Fixable, exact | 
Needs two reversal rates (see below).
 | 
Changes spreading at c | 
Ruled out as written | 
Heading-keeping T sends a small front at c, but most T still spreads slowly. A single T-level field also cannot carry gravitational waves, which carry two polarisations.
 | 
Falling by nudges | 
Ruled out | 
T has a rest frame, so moving objects meet more T head-on and feel drag. Orbits would decay. Particles also lose their velocity: no inertia.
**Errors in the draft**

One reversal rate gives zero average speed. Two rates (left-to-right and right-to-left) are needed. Then the clock slows by exactly √(1 − v²/c²), checked numerically.

That ratio between the two rates is stored momentum, so "velocity is not stored" is wrong. Without it there is no inertia.

Moving matter then burns less T and light burns none. Gravity would then come from the wrong source, an old ruled-out theory (Nordström's). Light must gravitate too.

The fading-gravity idea is correct only if refills go into empty cells. Vacuum then sits completely full.

A purely random graph has no dimension: every cell is within a few hops of every other. Use random points in 3D joined to near neighbours.

2D simulations give a logarithmic pull, not 1/r, so they cannot test inverse-square gravity.

Slowing clocks alone bends light by half the observed amount.
**Proposed rule changes**

**Particles as two amplitudes.** Each particle carries a right-moving and a left-moving amplitude per cell. Each funded step mixes them by an amount set by mass × local T level, then shifts them. Drop the nudge rule. In a test, particles of three different masses all fell at the same rate (within 1.3%), giving free fall and the equivalence principle together.

**A hop needs two funded cells.** Moving needs both the source and target cell funded; ticking needs one. This gave the full observed light bending (4.006 vs 4 in GR units).

**Feed T from the boundary only.** Each matter event burns T with a small probability, so burning scales with mass. T's hop rate falls as T level rises, which makes clock rate the exponential form GR needs. Checked as continuous equations only, not yet with 0/1 cells.
**Possible predictions**

How strongly an object pulls would depend on its event rate, not only its energy: so composition and temperature would matter. Existing experiments already limit this.

Heavier particles fall very slightly slower, by about 1 part in 10³⁹ for a proton. Far too small to measure today.
**Reading**

Hamilton and Lisle, "The river model of black holes" (2008)

Feynman and Hibbs (checkerboard); Gaveau, Jacobson, Kac and Schulman (1984)

Bialynicki-Birula (1994); D'Ariano and Perinotti (2014), Dirac cellular automata

Bell, "How to teach special relativity"

Edwards (ed.), Pushing Gravity; Carlip, "Aberration and the speed of gravity" (2000)

Collins et al. (2004), Planck-scale preferred frames; Bombelli, Henson and Sorkin (2009)

Will, "The Confrontation between General Relativity and Experiment"
Not verified by the reviewer: the gamma-ray burst dispersion limits. Its small simulation of the literal 0/1 cell rule was inconclusive.

## Second review (Fable 5.2)
Neighbour push survives with one change: each cell should read the difference in its neighbours' T levels, not count their ticks. With that change, a 2D orbit held its energy and angular momentum to three decimal places over three orbits. It still fails relativistic tests until nudges scale with the packet's energy and speed.
 | 
Topic | 
Verdict | 
Detail
 | 
Push direction and law | 
Works | 
Acceleration points down the slope of ln(tick rate). Strength matches the clock slowdown only if the nudge per tick is about c²/2; the 1D test used a nudge 250 times too weak.
 | 
Counting neighbour ticks | 
Fails | 
A packet hops right after its own cell ticks, so the cell behind under-nudges: drag of about half a nudge per cell crossed. A 2D orbit lost half its angular momentum in a fifth of an orbit.
 | 
Random tick timing | 
Fails | 
Shaking eventually wins. In a longer run, packets reversed and drifted toward more T.
 | 
Reading neighbour T levels | 
Works at low speed | 
On each own tick, nudge by the difference of the two neighbours' ln T. Orbits stay stable.
 | 
High speed | 
Fails as written | 
Mercury's orbit gets 0 to 1/3 of GR's shift; light bends by half the observed amount; speeds can exceed c. Fix: nudge in proportion to energy × (1 + v²/c²), plus the both-funded hop rule. That gave GR's values (continuous equations only).
 | 
Moving clocks | 
Not covered | 
The movement timer alone gives no √(1 − v²/c²). The first review's two-rate rule still applies.
 | 
Equivalence principle | 
Only for slow packets | 
At speed, nudges must scale with energy. Photons and binding energy must be nudged in proportion to their energy too.
 | 
T speed | 
Must equal c | 
T must spread as a wave, not by diffusion: diffusion made the pull lag 35–39° behind a moving mass. A single T level still cannot carry gravitational waves.
 | 
Inbox wait | 
Needs a fix | 
Waits add up, so light speed scales with f, not f². Fix: the movement timer advances by the target cell's funding fraction.
 | 
Lone masses | 
Needs a rule | 
Holding a packet must cost T per tick in proportion to its energy, or a lone mass would not gravitate.
 | 
Edge rule | 
Not as stated | 
A fixed threshold makes bigger black holes brighter, the opposite of Hawking. Needs: pair energy set by the local slope of tick rate, random draws with heat-like (Boltzmann) weights, and an inward partner with negative energy so the hole actually shrinks.
 | 
Crowding | 
Merge | 
Merge packets on overflow, with a small first-come queue below it. Merging adds energy and momentum, needs no arrival order and keeps cell memory finite. Not simulated.
**Possible measurable difference.** If a packet's own T use slows its cell, heavier particles fall very slightly slower: about 1 part in 10¹⁹ for a proton, with Planck-sized cells. Not yet simulated.
**Next simulations**

**Light bending and Mercury.** Use the level-difference push with energy-scaled nudges and the both-funded hop, around a fixed mass, at least 1,000 cells out. Target: bending factor 4 and GR's perihelion shift. Repeat on random points instead of a lattice.

**A composite object.** Two heavy packets with a photon bouncing between them. Check it falls like a single packet, and that its tick rate slows by √(1 − v²/c²) at 0.3–0.9c.

**Two bodies with live T.** T spreads as a wave from the boundary and is used up in proportion to energy. Measure the pull's lag angle and any slow loss of orbit.

## Third review: two-layer simulations (Fable 5.2)
The two-layer model passed its biggest test: a T layer that carries waves leaves no wake behind a steadily moving mass, just as Einstein requires. Your waiting rule also produced a frozen core with a horizon well outside it, once tightened. All runs were 2D.
 | 
Experiment | 
Result | 
What it means
 | 
Moving mass, undamped wave T layer | 
No wake. Drag at 0.1, 0.3 and 0.6 c faded to zero over time; a shaken mass did radiate. | 
Passes: steady motion doesn't radiate, accelerated motion does.
 | 
Moving mass, damped wave layer | 
Damping brings the wake back. At 0.3 c, damping of 0.001, 0.01 and 0.1 per step gave pull lag of 2.2°, 10.7° and 31.8°. | 
T must flow with almost no viscosity.
 | 
Moving mass, diffusing T | 
Pull trails behind by 34–38°. | 
Ruled out, as expected.
 | 
Nudge by T level on a wave layer | 
A moving mass pushes itself forward and repels bodies behind it: a runaway. | 
Nudge by T current instead.
 | 
Waiting rule as written | 
No maximum density: neighbours top up a starving cell just before handing over, so 98% of packets piled into 5 cells. | 
Too loose.
 | 
Stricter "afford" rule | 
A hop is refused unless the receiver can pay for its whole inbox plus the newcomer. Depth then hits a ceiling set by the system: about 0.8 × T sharing rate × T supply level / cost per operation (27 runs). | 
Maximum density emerges, as you predicted.
 | 
Frozen core and horizon | 
Zero-T core of radius about 7 cells; fastest packets escape only from beyond 25 cells. No packets escaped after feeding stopped. | 
A real horizon forms well outside the jam. Evaporation needs an explicit edge rule.
 | 
Sphere lattice | 
Carries two shear waves and one compression wave, but none of the stretch-and-squeeze pattern gravitational waves have. | 
Each sphere needs a shape that can deform, and three extra wave types must be removed. Gravitational-wave data favour the pure stretch-and-squeeze type by an enormous margin (LIGO-Virgo).
 | 
Hot vs cold | 
Charging only for particles' internal ticks gives the wrong sign; charging rest plus motion energy gives half the needed effect. | 
Cells must charge for total energy, including binding energy. Otherwise aluminium and iron would fall differently by 5 × 10⁻⁴; lunar laser ranging allows only 4 × 10⁻¹⁴ (source).
**Changes to the model**

T layer: wave-carrying, with negligible damping. Packets are nudged by T current, not level.

Replace the waiting rule with the afford rule, and set the nudge strength to c².

A frozen core must keep pulling in proportion to its contents. Right now frozen matter spends nothing, so its pull stops growing as matter piles in.

Give each cell a deformable shape to carry gravitational waves, with the three extra wave types removed (not yet tested).

Charge T for total energy. Hops are free: with Planck-size cells, an iron atom makes about 3 × 10¹² hops per tick.
Not yet done: 3D runs, a collapsing cloud, the jam on a wave T layer, any edge rule.

## Fourth review: GR scorecard and dark sector (Fable 5.2)
With two fixes, the model matches general relativity at the first level of corrections beyond Newton, and its gravitational waves have the right two polarisations. It differs from GR only in the strongest fields: it has no true horizon, and black hole shadows come out 4.6% larger. It explains neither dark energy nor dark matter in any new way.
**How the rules combine.** Clock rate f, hop rate f² and energy-scaled nudges together make matter move exactly as in a curved spacetime, viewed from the substrate's rest frame. In the undamped T layer, a mass's 1/r pull is stored in each cell's running tally of T shortage, not in its T level, so f must read that tally.
 | 
Test (3D) | 
Result | 
Observation
 | 
Gravitational redshift | 
Matches GR | 

 | 
Light bending | 
1.0003 × GR (1.020 on a lattice with random funding) | 
Matches
 | 
Radar echo delay (Shapiro) | 
1.0001 × GR | 
Matches Cassini's bound
 | 
Mercury's perihelion | 
1.001 × GR if f = exp(−tally); 1.168 × GR if linear | 
Exponential version passes. This is a choice, not a prediction.
 | 
Frame dragging (rotating mass drags orbits) | 
None as written | 
Gravity Probe B measured it: ruled out without fix 2
 | 
Hidden rest frame (α1) | 
α1 = −8, e.g. Mercury's orbit shifted 990″/century by our motion | 
Bound is about 10⁻⁴: ruled out without fix 2
 | 
Self-gravity falling (Nordtvedt) | 
η = 8 | 
Lunar laser ranging: about 5 × 10⁻⁴. Ruled out without fix 2.
 | 
Momentum conservation | 
Broken by the spending rule as written | 
Ruled out without fix 1
**Fix 1: bill like the nudge.** Charge each cell energy × (1 + v²/c²) × its funding fraction, mirroring the nudge rule. Momentum is then conserved.
**Fix 2: tallies for moving mass.** Add three link tallies fed by moving matter's momentum. The model then reproduces GR's full two-body equations (Einstein–Infeld–Hoffmann): the hidden-frame effect, the Nordtvedt effect and missing frame dragging all vanish.
**Frozen core.** Bill every held packet on every update. What a cell can't pay becomes debt (negative T) that drains outward by normal sharing. The core's pull then tracks its contents exactly (ratio 1.000–1.001, up from as low as 0.06). The frozen region and the horizon outside it still form, and nothing escapes once feeding stops. Caveat: this was tested on the diffusive layer; it is not yet unified with the undamped wave layer.
**Gravitational waves.** Add nine more tallies alongside the existing one (ten in all, the same count as GR's metric), fed by momentum crossing links. Matter reads all ten as its local geometry. Four conservation laws remove the extra waves automatically; nothing is deleted by hand. On a 200³ lattice, 97–99.7% of the far-field wave was the two GR polarisations, with amplitude 0.96–1.01 × the textbook formula, travelling at 0.997–1.000c. Not done: the full nonlinear version, and orbital decay.
**Dark energy.**
 | 
Option | 
Result
 | 
New cells created at a constant rate per cell | 
Behaves exactly like a cosmological constant (w = −1). Best match, but packets' stored velocities must be diluted as cells are inserted, or orbits widen far faster than lunar ranging allows.
 | 
Creation in proportion to T level | 
Same as above
 | 
Creation in proportion to T starvation | 
Ruled out (w = +1; expansion history off by up to 86%)
 | 
Energy of the T layer itself gravitates | 
Either 10¹²³ times too large, or behaves like ordinary matter. Ruled out.
 | 
No new cells, uniform T drain | 
w = −1 only for one special drain law; observed w is about −1.03 ± 0.03 (recalled).
**Dark matter.**
 | 
Candidate | 
Result
 | 
Unseen quantum activity draining T | 
Uniform: no pull. Tied to ordinary matter: rotation curves still fall, and lensing stays on the gas. Ruled out.
 | 
Energy of T currents | 
300,000 times too weak. Ruled out.
 | 
Fading gravity (screening) | 
Wrong direction: pull drops off. Ruled out.
 | 
Nonlinear flow law (MOND-like) | 
Flattens rotation curves, but fails the Bullet Cluster and the cosmic microwave background (recalled). Ruled out on its own.
 | 
Cold packets that only draw T | 
Passes everything, but that is ordinary cold dark matter: nothing new.
Only rotation curves were computed; the other dark matter checks are arguments.
**The measurable difference.** With both fixes, the model equals GR everywhere except in very strong fields, because f = exp(−GM/rc²) never reaches zero: there is no true horizon. The light ring sits at 5.437 GM/c² instead of 5.196, so shadows are 4.6% larger, and ring-down after mergers is about 4.4% lower in pitch (estimate). The Event Horizon Telescope's measurement of Sgr A* (−0.08 ± 0.09) sits about 1.4 standard deviations from the model's +0.046: not ruled out yet, but sharper images could decide it.
Not done: evaporation, random graphs instead of lattices, massive orbits run cell by cell, the cosmic microwave background and early-universe tests.

## Growing substrate: simulation results (Fable 5.2)
No local growth rule tested so far makes space expand. New cells get added, but old cells don't move apart: the network crumples into a tangle where everything stays a few hops from everything else. Light-like waves and the cosmology equations, by contrast, work.
 | 
Rule (grown to 1.28 million cells, 64× the start) | 
Distance growth vs expected 4.0× | 
Shape
 | 
Pachner moves (split a tetrahedron, plus local flips) | 
1.00× | 
Crumpled: dimension up to 4.6, hubs up to 143 links
 | 
Pachner, every cell once per generation (deterministic) | 
1.00× | 
Same: not caused by randomness
 | 
Pachner, births and deaths 3:2 | 
Distances shrank to 0.37× | 
Collapsed
 | 
Edge split (new cell on a link) | 
1.09× | 
Hubs up to 787 links
 | 
Edge split with a degree cap | 
1.59× | 
Tree-like
 | 
Points in a box (scaffold; calibration only) | 
3.1–3.5× | 
3D, but the hidden map does the work
 | 
Fresh random 3D network (no growth) | 
3.7–3.8× | 
Passes everything: the measurements are sound
This matches earlier research: random 3D meshes collapse into crumpled or tree-like shapes. In causal dynamical triangulations, researchers recovered a proper extended universe only by adding a built-in time-slicing to the mesh (recalled). Your oververse clock and generation counter could play that role. That is the next rule to try.
**Waves on a growing chain.** Wavelengths stretch exactly with growth (within 0.3%), the way light redshifts. Scattering falls with wavelength: 10% at 32 cells, 0.6% at 512. Light must use a first-order hop rule; a second-order wave rule blew up.
**Cosmology equations.**

Creation as dark energy alone is dead: matter would have to cross cells faster than light (best case 12× c).

All expansion as creation works: matter sits still in its cells at every era, and light arrival times and stretching match standard cosmology.

It fits DESI's distance data (χ² 8–10 for 13 numbers; a constant birth rate gives 15,225), but only because the birth rate is set to track the measured expansion. The model does not yet predict the history.

Birth interval per cell: 4.8 billion years today, 2.75 billion at redshift 1, 209,000 years when the cosmic microwave background formed.

Velocity dilution is required: without it orbits widen 1,800 times faster than lunar ranging allows.
**Constraints on T from gravitational waves.** Ripples in the T layer (gravitational waves) must travel at exactly c (GW170817: within about 1 part in 10¹⁵) and slow near masses exactly as light does. T itself can flow at any speed, like water whose waves outrun its current. Damping must be essentially zero (roughly 10⁻⁶⁰ per Planck cell at most, my estimate): T behaves as a superfluid. Link capacity is a separate, free number that sets the maximum density.
**Growth rule direction from the author.** Growth should be deterministic and independent of local activity: each cell runs a counter on oververse time with its own phase, inherited from its parent, or an outside cell-maker adds cells. Counting local ticks would make dark energy clump around masses.

## Deterministic growth: simulation results (Fable 5.2)
Deterministic refinement makes space grow correctly, but only if space starts as a regular crystal. Each cell splits along a labelled edge when its counter fires (newest-vertex bisection). From a crystal start it stays 3D, even and free of hubs over 512× growth (42 million cells), and light-like waves spread in round fronts. From a random start it fails, because the rule copies each starting cell's shape forever.
 | 
Run | 
Distance growth | 
3D | 
Hubs | 
Round wave fronts
 | 
Labelled bisection, crystal start, 512× | 
8.00× vs 8 expected: pass | 
Pass | 
Pass (max 26 links) | 
Pass: 1.010–1.015 (threshold 1.02)
 | 
Labelled bisection, random start, 64× | 
Pass on one graph, fail on the other | 
Fail (up to 3.9) | 
Pass | 
Fail: off by a factor of 3–4.5
 | 
Edge-midpoint refinement, random start | 
Partial | 
Fail | 
Fail | 
Not run on random start
 | 
Ablation: random split edge | 
Fail (1.2–2.5×) | 
Fail (5.0) | 
Fail (847 links) | 
n/a
 | 
Ablation: Pachner (Plan A) | 
Fail (1.0–1.4×) | 
Fail (4.6) | 
Fail | 
n/a
**Hops vs waves.** Inside a crystal, spheres measured in hops are polyhedra (16–73% out of round), as predicted. Waves are round anyway, as on an ordinary cube grid, as long as the pulse is at least 4 cells wide. So the lumpiness is invisible to physics at long wavelengths. Light does slow in unequal steps across each three-level refinement cycle.
**Why the random start fails.** Each starting tetrahedron is refined into copies of one reference shape, so space is only flat where the pieces happen to fit together, which is 23% of edges here (likely cause; not isolated by a run). A local rule that makes a flat start from a random mesh has not been found.
**Clocks.**

**Absolute counters:** whatever the schedule, the mesh at each generation boundary equals the uniformly refined mesh.

**Child keeps parent's phase:** births are even in time, but regions differ by 21–30% in cell count mid-cycle, and wave fronts distort.

**Second child offset by 0.618:** space is even (within 2%) and fronts nearly round (1.021), but 90% of births bunch into 26% of each cycle.

**Reset at birth:** phase-locks; 90% of births happen in one tick.

No clock variant was even in both time and space.
**Still open:** a local rule that produces a flat start; waves run during growth (only frozen snapshots so far); rotating tilings (pinwheel in 2D, quaquaversal in 3D) as a route to isotropy from any start.

## Quantum layer
Open questions ride inside packets, and only resolutions are broadcast. When an interaction has several allowed outcomes, the cell does all of them. The copies carry the question with them, at light speed or less. The first copy to settle the question posts the answer on a non-local board. This layer is design only; nothing has been simulated yet.
**Rules**

**Every allowed outcome happens.** Each copy carries the question's ID, its undecided values (a few scalars) and an amplitude with a phase.

**One slot per alternative.** A cell holds one packet per alternative, because copies of the same question are versions of one particle, not separate particles.

**Copies of the same question merge.** When they meet in a cell, their amplitudes add (interference). The question stays open, with fewer copies.

**Different questions combine.** A copy meeting an unresolved copy of another question produces results tagged with both.

**Resolver events.** A question resolves when a copy meets a packet with no open questions, in a way that depends on which alternative it is. A first-contact rule is close enough for a first simulator.

**The board.** The first copy to resolve posts the question ID, the outcome and the direction it was measured along. Each copy then picks its winner with probability equal to its weight squared (the Born rule). Other copies read the entry when their cell next ticks, and die or update. The entry is wiped once every copy has checked in.

**Timing.** The board can be slow in oververse time. The oververse can pause cells while it updates, so from inside it looks instant.
**What it should reproduce**

A beam splitter: one detector clicks, with the right odds.

An interferometer: copies recombine and cancel in some places and add in others.

A Bell test: correlations beat Bell's limit, while each side alone stays 50/50, so no messages can be sent.

Decoherence: big objects, which touch many packets, resolve almost at once. Isolated pairs stay open over long distances.
**Cost and compression**

Open questions cost only T in their packets. The board holds only partly resolved questions.

The exponential cost reappears as copy counts when many different questions tangle together. Usually they resolve first.

Cheap exact compression exists for restricted physics: limited operation sets (the Gottesman–Knill theorem), non-interacting particles, and low entanglement (tensor networks). No known scheme covers everything.

A lossy or limited scheme predicts that large quantum computers fail in a characteristic way. Machines of around 100 qubits have so far behaved as standard quantum mechanics predicts.

If entangled computation costs extra T, a large quantum computer would gravitate very slightly more. This is almost certainly unmeasurable.
**Gravity of superpositions.** Copies share their T cost, so gravity follows the average of the alternatives until the board settles them. The model therefore predicts that gravity cannot entangle two masses. The planned gravitationally induced entanglement experiments will test exactly this.
**First simulator.** Implement rules 1–6 in 2D, then run the beam splitter, interferometer and Bell test.

## Quantum board: simulation results
With the corrected rules, the board design reproduced every standard quantum test against an independently written reference. The one exception, expected in advance, is identical photons: packets that are distinguishable data records fail until identical particles share one question. Because the corrected design amounts to a wavefunction held in the hidden frame, passing shows the code is right, not that the design is validated.
 | 
Test | 
Result
 | 
Beam splitters 50/50 and 90/10 | 
Pass (0.5002, 0.9005)
 | 
Interferometer, 17 phases | 
Pass (exact)
 | 
Partial which-path marker | 
Pass: visibility = marker overlap, exactly
 | 
Quantum eraser, normal and delayed | 
Pass: interference returns only when the marker is read in the "erasing" basis
 | 
Bell (CHSH), either side first or same tick | 
Pass: S = 2.8284 exact (Bell's limit is 2)
 | 
No faster-than-light messaging, 7 conditions on Alice's side | 
Pass: Bob's statistics unchanged to 10⁻¹⁶
 | 
Three-particle GHZ, all 6 settling orders | 
Pass: M = 4 (local limit 2)
 | 
Nested interferometer; unequal arms | 
Pass
 | 
Hong-Ou-Mandel (two identical photons) | 
Fail with distinguishable packets (0.5 coincidences vs 0); pass once labels are symmetrised
 | 
Entanglement swapping via linear optics | 
Fail with distinguishable packets; pass when symmetrised
**The reference caught a real bug.** A detector deleted the absorbed packet's record, which shifted Alice's results from 0.50 to 0.78. Detectors must keep the full record of what they absorbed.
**Every design choice proved necessary.** Each ablation broke something:

No board: 25% double clicks, S = 0.71.

Per-packet scalars instead of a joint table: S = 1.41; GHZ fails completely.

Settling all branches (the original rule): wrong odds in the nested interferometer, and Alice could signal to Bob (0.50 vs 0.77).

Loose merging: interference survives a full which-path marker.

Ignoring board entries posted on the same tick: contradictory outcomes.

Markers that settle instead of entangling: invisible to visibility tests; only the eraser exposes it.
**Cost.** The board stays tiny (at most 4 entries; each lives one tick). The memory is in the question tables, which grow exponentially: exactly 2ⁿ amplitudes after n weak scatterings (16,384 at n = 14). If photons share untracked surroundings, they all glue into one question that never closes. With garbage collection (closing questions with nothing live), a steady source kept at most 14 questions open. Without it, half of all photons leaked a question.
**Design rules that came out of the run:** a joint amplitude table per question; broadcast outcomes; settle only what the detector measures; strict merging; a global order visible within each tick; markers that entangle; detectors that keep records; questions merge when their packets interact; identical particles that might meet share one question.
Not done: relativity (out of scope), wave packets longer than one cell.

## Gravity of superpositions and signalling
Without a fix, the model lets Alice signal faster than light through gravity. The chosen fix: gravity follows the actual random T burns, and each burn nudges the question's amplitudes. If unsettled copies share their T cost, a gravity meter near one branch can tell whether the other branch was settled. Agreeing a code beforehand does not change this, since every channel needs one. The board itself is fine: it only links random outcomes.
**What Bob can and cannot affect.** Nothing Bob does locally (measuring or not, mirrors, stepping out of the stream) changes Alice's particle counts, directions or interference, in standard quantum theory or in this model. This is confirmed by loophole-free Bell tests and by the quantum simulator. In the model as written, though, Bob's choice changes the spread of the gravity reading near Alice's copies. The average stays the same: for example, 10,000 copies give 5,000 ± 0 masses if Bob stays out, 5,000 ± 50 if he measures. No experiment has ever measured the gravity of a superposed mass.
 | 
Option | 
Blocks signalling? | 
Cost to the model | 
Testable prediction
 | 
Random T burns: gravity reads actual burns, and each burn posts a weak entry on the board | 
Yes, exactly | 
No new machinery; slight heating and a blur length | 
Trade-off between coherence time and gravity noise
 | 
Chaotic but deterministic T | 
Only if it acts as above and can't be learned from inside | 
None beyond the above | 
Noise spectrum set by T dynamics
 | 
Each branch carries its own gravity | 
Yes, exactly | 
Gives up shared cost and "gravity cannot entangle" | 
Gravity entangles masses
 | 
Lazy settlement: copies keep gravitating until news reaches them at light speed | 
Yes | 
Two ledgers; total mass temporarily 1.5× or 0.5× | 
Superpositions feel their own gravity; no noise needed
 | 
Field as detector (Penrose-like threshold) | 
Not below the threshold | 
 | 

 | 
Accept that the signal is tiny | 
No, only in practice | 
None | 
A 25 kDa molecule moves a test mass about 10⁻³⁹ m
**Reviewer's recommendation (Fable 5.2).** Use the first option, built from existing parts: T burns are already discrete, so let gravity read them and let each burn update the board. Second choice: lazy settlement, if no noise is wanted.
**Decision.** Random T burns drive gravity. T burns are already discrete and random, so the only new piece is that each burn nudges the board. Lazy settlement was rejected: it keeps unsettled copies gravitating, and their bookkeeping open, long after the question is effectively answered.
**Next for this rule:** set the burn noise inside the allowed window (enough to block signalling, below precision-gravity limits), and add the burn-plus-nudge to the quantum simulator to confirm Bob's gravity readings can't reveal Alice's choices.

## Random T burns: results (Fable 5.2)
The random-burn rule blocks gravitational signalling exactly in the simulator, and current experiments leave it plenty of room: about 6 orders of magnitude in burn strength and about 5 in blur length. It also makes a concrete prediction that future space experiments could test.
**The rule, made precise.** A small "blur" region of size R0 holding n nucleons burns T in random informative events at rate s1 × n. Gravity is the field of the actual burn record. Each burn posts a weak which-branch entry that updates the question's amplitudes. The cost of blocking signalling is gravity noise of at least Δg / √(8Γ) per √Hz, where Γ is how fast superpositions lose coherence (confirmed to 0.3% by Monte Carlo).
 | 
Quantity | 
Allowed range | 
What limits it
 | 
Informative burns per nucleon (at R0 = 10⁻⁷ m) | 
5.7 × 10⁻¹² to 8.7 × 10⁻⁶ per second: one per 1.3 days to one per 5,500 years | 
Below: LISA Pathfinder's gravity noise floor. Above: heating of cold atoms.
 | 
Blur length R0 | 
7 × 10⁻¹⁰ m to about 5 × 10⁻⁵ m | 
Below: underground X-ray limits. Above: inverse-square law tested to 52 µm.
These are order-of-magnitude bounds; mapping published collapse-model limits onto this rule is the reviewer's own derivation. Sources: LISA Pathfinder, cold-atom heating, X-ray bound, 25 kDa molecules, inverse-square at 52 µm.
**Simulator.** The rule lives in a subclass; the original simulator is untouched and its suite gives the same results.
 | 
Test | 
Result
 | 
Bob's full burn record whether Alice settles, never settles, has no detector, changes basis or timing | 
Pass: identical to 10⁻¹⁶ (exact), χ² p = 0.73 and 0.83 (noisy meter, 50,000 runs each)
 | 
Ablation: burns without the amplitude update | 
Fails as predicted: Bob can tell (differences up to 0.24)
 | 
Interference loss matches the predicted back-action | 
Pass (exact to 10⁻¹⁶; sampled worst z = 1.1)
 | 
Which-path knowledge vs visibility stays within quantum limits | 
Pass
 | 
Photons beside a burning mass | 
Pass: unaffected
**The testable prediction.** Keeping N nucleons in superposition for time τ requires gravity noise of at least 4.16 × 10⁻⁶ fm s⁻²/√Hz × √(Nτ). Today's record is about 175 nucleon-seconds. The rule is ruled out if anyone holds Nτ above about 1.75 × 10¹¹ nucleon-seconds in superposition: for example, 10¹⁰ atomic mass units for 100 seconds, as proposed for space missions like MAQRO.
**Not yet done:** burns give no momentum kicks and gravity doesn't act back on packets in the simulator; cross-check against published space-time diffusion bounds; relativistic consistency of the hidden-frame board.

## Edge-case tests (designed by Fable 5.2, not yet run)
The three tests to run first each probe a seam between layers that earlier rounds skipped, and the reviewer's quick checks suggest the first two may already force rule changes. Tags: F = could falsify the model; C = internal consistency; P = new prediction.
 | 
# | 
Test | 
Tag | 
Why it's an edge case | 
Pass if | 
Cost
 | 
1 | 
Orbiting pair as a gravitational-wave source | 
F | 
The wave test's source was built to conserve by hand; a self-gravitating pair needs gravity's own stress. Quick check: half the amplitude, up to 88% wrong-type waves. | 
Amplitude within 3% of GR; wrong-type waves under 3% | 
15 min
 | 
2 | 
Light and the burn record | 
F, C | 
Photons currently don't burn, so light wouldn't gravitate. Making them burn may scatter distant X-rays visibly. | 
Light gravitates, no signalling, under 10% of keV photons from z ≈ 6 disturbed | 
15 min
 | 
3 | 
Uniform universe plus one lump | 
C, F | 
Growth runs switched off the background pull by hand. Light might redshift twice, or structure grow wrongly. | 
Redshift within 1%; lump growth within 5% of standard cosmology | 
1 h
 | 
4 | 
Speed vs wavelength on the crystal mesh | 
F, P | 
Short waves may travel at slightly different speeds; gamma-ray bursts limit that tightly. | 
Any speed error shrinks at least as fast as (cell / wavelength)² | 
30 min
 | 
5 | 
Staggered births with light and a Bell pair | 
F, C | 
Splitting cells could multiply photons or shift odds non-locally. | 
Photon-to-matter ratio even to 10⁻⁵; Bob unaffected to 10⁻⁹ | 
1 h
 | 
6 | 
One clock-rate curve for three black-hole numbers | 
P | 
Shadow, innermost orbit and ringdown must all fit one curve; a tuned shadow left ringdown damping 20% low. | 
One curve fits all three | 
5 min
 | 
7 | 
Gravity-mediated entanglement | 
P, C | 
The model's headline prediction: gravity never entangles masses. | 
No entanglement, to 10⁻⁹ | 
10 min
 | 
8 | 
Matter-wave interferometer in a T gradient, burns on | 
C | 
Motion, gravity and burns have never run together. | 
Phase within 10⁻³ of standard | 
3 h
 | 
9 | 
Photon bunching and fermions vs one packet per cell | 
C | 
Bunched photons share a cell; exclusion may get tied to cell size. | 
Probabilities exact to 10⁻⁹ | 
20 min
 | 
10 | 
Entangled partner swallowed by a frozen core | 
C | 
Frozen cells never tick, so board entries may never clear. | 
Outside unaffected; open questions bounded | 
20 min
Key data the tests lean on: double-pulsar decay, tensor-only gravitational waves, supernova time dilation, GRB 221009A dispersion limits, GW250114 ringdown.
**Run first: 1, 2 and 3.** Reviewer's quick-check results for 1, 2 and 6 are unreviewed.

## Edge tests 1–3: results (Fable 5.2)
All three seams hold once four rules change. The biggest change: random burns must happen everywhere at a small background rate (regime G). The burns-only-where-mass-is version (regime P) is ruled out by distant light.
 | 
Item | 
Result | 
Key numbers
 | 
Regression (Mercury) | 
Plan's fix fails; fuller fix passes | 
Shape stress only: β = 0.748 (observed 1 ± 2 × 10⁻⁵, Genova 2018). Adding gravity's field energy to the scalar tally: β = 1.000.
 | 
Light vs random kicks | 
Regime P closed; regime G survives | 
Gamma-ray burst GRB 090510 timing, FIRAS microwave spectrum and quasar ULAS J1120+0641 images leave 0% of regime P's window. Regime G keeps 7 decades at R0 = 10⁻⁷ m (λ = 1.8 × 10⁻²³ to 1.3 × 10⁻¹⁶ /s).
 | 
Different colours of light arrive together | 
Constraint | 
T supplied per cell per tick must be worth at least 1.37 Planck energies
 | 
Test 1: orbiting pair as wave source | 
Pass | 
Amplitude 0.988–0.990 of GR; wrong-type waves 0.1%. Ablations as predicted: matter only 0.500, wrong sign 0.012.
 | 
Test 3: universe plus one lump | 
Pass, with a new rule | 
Lump grew 6.03× over 10× expansion (theory 6.01). Double-counting ablation 1.51 as predicted.
 | 
Test 2: photon burns in the engine | 
42/42 checks as required | 
Light pulls a static body 2× as hard as dust; parallel beams don't attract; no signalling (≤ 7 × 10⁻¹⁶); fringes lose exactly the predicted amount.
**Rule changes adopted** (pending the author's review):

Gravity's own field feeds its full energy and stress into all ten tallies, not only shape stress.

Light and matter use regime G: a small background rate of informative burns everywhere. Alternatively, light gets its own informative rate at least 3,000 times lower than matter's.

Only density above the birth schedule pulls. When cells are born, T currents are shared among the new parallel links and the tally thins as 1/a.

Matter's internal stress also feeds the shape tallies.
**Open:** a cell-level rule for "the tally thins as 1/a"; with simple inheritance rules, a bound body's field drifts about 1,600 times faster than lunar ranging allows. Also not done: a full 3D wave run, orbital back-reaction, cell-level random creation.

## Edge tests round 2: results (Fable 5.2)
Two results change the picture. Regime G now predicts that a proposed gravity-entanglement experiment would lose almost all interference even with a single mass, a sharp and near-term test. The model's black-hole ringdown sits just outside the tightest GW250114 interval.
 | 
Item | 
Result | 
Key numbers
 | 
A: what a newborn cell inherits | 
Pass with rule (a) | 
Rule (a): copy T level and tally, share currents among new links, and each tick relax each link current halfway toward the tally difference across it. Gravity strength stays at 1.0000–1.0002; drift extrapolated to Planck ticks is about 10⁻⁵⁵ against a limit of 3.5 × 10⁻⁴ (lunar ranging 2021). Repair time grows about linearly with distance; diffusion (r²) is the trap, as predicted.
 | 
D: gravity-mediated entanglement | 
Negativity 0 (as the model requires) | 
Ablation reproduces Bose et al. phases (0.439, −0.126 rad). Headline: the background burns dephase a mass, so a 10⁻¹⁴ kg mass held 2.5 s loses at least 94% of its fringes anywhere in the surviving window. Half visibility needs mass ≤ 5 × 10⁻¹⁵ kg.
 | 
C: strong field, not fitted | 
Tension | 
Shadow +4.6% (1.4σ from EHT Sgr A*); ring frequency −4.4%, outside GW250114's pSEOBNR 90% interval [0, +4%] but inside pyRing's. No single extra coefficient fits both frequency and damping. The real remnant spins; the model has no spinning solution yet.
 | 
B: wave speed vs direction | 
Light passes; tallies need a rule | 
Light isotropic to 10⁻¹⁶; LHAASO limits cell × tick to ≤ 8 × 10⁻²⁸ m. One number per link fails by polarisation (speed² 1.0 along vs 0.094 across). Recommended: ten numbers per cell in the crystal's frame (passes by construction, needs the bisection labels).
 | 
E: partner swallowed by a frozen core | 
Rule (i) recommended | 
Fix answers at posting: fringes and Bell (2.828) intact, Bob unaffected, no lingering board entries. Settling on entry breaks fringes (Bell drops to 1.414).
**Adopted (pending the author):** inheritance rule (a); frozen-core rule (i); tally transport in the crystal's frame.
**Open:** a tensor wave operator and spinning black holes for the ringdown tension.
**Audit: existing interferometers don't close regime G.** With burn-noise dephasing added, the window is unchanged (40.3 of 40.3 square decades remain). The closest existing experiment, the Stanford gravitational Aharonov–Bohm test (Overstreet), falls about 12 orders of magnitude short of binding; 25 kDa molecules, the 16 µg cat state, atom fountains and neutrons fall 14–23 orders short. The headline loss is softer than first reported: 0.942 was at a blur length of 42 µm; at the 52 µm edge it is 0.86, and at 100 µm it would be 0.41. Seeing clear fringes from the proposed 10⁻¹⁴ kg, 250 µm, 2.5 s mass would close regime G entirely. Contingency repairs were costed (time-averaging the record over about 20 s works without signalling); none is needed now.

## Edge tests round 3: results (Fable 5.2)
One rule now underlies everything: amplitudes may move only by local steps that preserve the total. Every rule that broke it in these tests either let Alice signal to Bob or lost probability. Identical particles pass exactly; the remaining misses are small and specific.
 | 
Item | 
Result | 
Key numbers
 | 
9: bunching and fermions | 
Pass | 
Two-photon bunching, three-way splitter and fermion statistics match exact theory to 10⁻¹⁶. Capping cells at one packet breaks bunching; cells must store counts per state with no cap.
 | 
Per-cell clocks (board engine) | 
Pass with a queue rule | 
Merging copies when a cell lags signals (Bob 0.5 → 1.0); stamping arrivals and relabelling gives zero shift. Found and fixed (in a subclass) a simulator bug: the absorbing edge dropped a lost copy's tick, which also signals.
 | 
5a: amplitude at cell births | 
Pass on norm and Bell; marginal on scatter | 
Isometric birth keeps norm to 10⁻¹⁶ and Bob unaffected. Copying multiplies norm 7.9× and signals. Short-wave scatter 0.9–1.25% per generation vs 1% target; the volume-aware version passes marginally.
 | 
5b: evenness of staggered births | 
New clock rule D passes | 
Region contrast: inherited phase 0.22, offset 0.083, reset 0.0085, halved phase (D) 0.0017 and shrinking each generation. Only D reaches Planck isocurvature limits for any pattern size (after about 17–20 generations).
 | 
8: atom gravimeter in a T gradient | 
Pass with fractional gates; small burn-phase miss | 
Fractional ticks match the expected gravity phase to 10⁻⁴–10⁻⁵. Whole ticks blow up the norm; random on/off funding would erase fringes in caesium atoms held 70 s (Panda et al. 2024): excluded. Burns cost the expected visibility (within 1.2%) but shifted the phase by 0.013 rad (tolerance 0.002), unexplained; suspected small-geometry artefact.
**Rules adopted (pending the author):** cells store occupation numbers per mode with no cap; volume-aware isometric births; tick rate enters as a smooth fractional step; clock phases halve at each split (rule D); lost or absorbed copies keep their tick in the record.
**Open:** slowed light as a fractional step; a higher-order birth map.
**Burn phase shift: resolved.** For ordinary (non-relativistic) motion, burn noise provably cannot shift an interferometer's phase; it only reduces visibility. The toy's shift is a relativistic effect that falls as 1/c², and about half the reported number came from a simulation ring that was too small. For caesium or rubidium gravimeters it is about 10⁻³² rad, some 30 orders of magnitude below the 7 parts-per-billion agreement (Peters et al. 1999). The simulator bug where a lost copy dropped its tick is now fixed in the original quantum engine; every stored test result is unchanged.

## Consolidated review (Fable 5.2, end of autonomous session)
The model now has 31 rules, 29 of them backed by a stored test run. Three conflicts between rules adopted in different rounds are rated high, and the first could be fatal. The full review is in the workspace at /home/claude/review_final/REVIEW.md.
 | 
Conflict | 
Severity | 
Problem
 | 
C1: background burn noise vs undamped T waves | 
High | 
Random burns are white noise feeding wave tallies that may not be damped. A rough scalar estimate (not a model run) says they would radiate 10¹⁷–10⁴⁴ times the universe's critical density over its age. No run has tested this; the one 3D run quietly used damping. Being checked now.
 | 
C2: smooth fractional ticks vs slowed hops | 
High | 
Fractional ticks (which the gravimeter needs) don't slow light at all, and light bending was only shown with random funding, which is excluded for matter. No single smooth rule yet gives tick rate f and hop rate f².
 | 
C3: frozen core vs a clock that never stops | 
High | 
With f = exp(−tally) clocks never reach zero, so "frozen" is only "very slow", and swallowed packets keep board questions open forever. No compact object has been run under the current rules.
 | 
Birth schedule unset | 
Medium-high | 
Nothing sets the schedule; density 0.1% off schedule already fails.
 | 
Growth rules never run together | 
Medium | 
Inheritance (a), isometric births and clock D are compatible on paper only.
 | 
Ringdown | 
Medium | 
The model's own wave operator rings 24–27% above GR's gravitational mode; the −4.4% figure is a light-ring estimate.
**Scorecard.** Reproduces: redshift, light bending, perihelion (β = 1.000), frame dragging, binary wave amplitude (0.99 of GR), Bell 2.828427, no signalling to 10⁻¹⁶, bunching and fermions, gravimeter phase, cosmic stretch, lump growth. Live predictions: no gravity-mediated entanglement and strong single-mass dephasing; a gravity-noise floor; black-hole shadow +4.6%; a cell-size bound from photon dispersion. Not predictions: the expansion history, dark energy and dark matter are inputs.
**Three next steps:** (1) run burn noise through the undamped wave layer, then test a time-averaged or conserved-current record; (2) one smooth clock rule giving tick rate f and hop rate f² for light and matter; (3) one integrated 3D growth run with all growth rules and no damping.

## Conflict C1: burn noise radiation (Fable 5.2)
C1 is real: background burns as currently written fill the universe with gravitational waves, between 10¹⁷ and 10⁴⁵ times the critical density over its age. One repair survives, on one condition the author must decide: burns must be "breathing" (conserving energy and momentum and pushing equally in all directions), and gravitational-wave energy must be counted the way general relativity counts it.
 | 
Burn source | 
Result | 
Verdict
 | 
Energy-only (current rule) | 
Matches the estimate (0.987 of predicted rate); 7 × 10¹⁶ to 5 × 10⁴⁵ critical densities | 
Dead if wave energy gravitates; passes LIGO-Virgo-KAGRA only in 6 of 40 square decades
 | 
Conserved, random stresses | 
3.8× worse, now in real tensor waves | 
Dead
 | 
Conserved breathing | 
Tensor waves at 10⁻¹⁷ of the scalar case | 
Survives if wave energy is counted GR-style (0.9% of the naive sum, and shrinking with finer time steps)
 | 
Time-averaged record | 
Only a Gaussian average helps, leaving 5.7 square decades; a pulsar-timing estimate (recalled) may close it | 
Not robust
**Cost of the survivor.** The board update becomes a long-range pair sum rather than per-cell factors; back-action grows with separation (7× at 250 µm, 23,000× at 0.54 m); total mass is read without noise. The 94% single-mass prediction is unchanged. No-signalling passes on an exact 12-cell test (shift ≤ 2 × 10⁻¹⁶).
**Decision needed (author):** adopt breathing burns plus GR-style wave-energy counting. Then: test that rule directly, check that pure "gauge" tally waves don't move clocks or matter, and recompute the allowed window (large-separation atom interferometers may now bind).

## Conflict C2: one clock rule for light and matter (Fable 5.2, design study)
One candidate, a "staggered coin" rule, gives clocks that tick at rate f and hops at rate f² for both light and matter, with light bending and radar delay correct to about 0.4%. It isn't adopted: its misses are finite-wavelength lattice effects, but it adds a new risk that ties it to conflict C1.
**The rule.** Each cell mixes a packet's two amplitudes by an angle m·f ± χ, with the sign alternating cell by cell (a checkerboard), where cos χ = f². It is deterministic and preserves the total.
 | 
Criterion | 
Staggered coin | 
Current fractional gates
 | 
Light bending (target 4.00) | 
4.015 / 4.004: pass | 
0: fail
 | 
Radar delay factor (target 2.00) | 
1.996: pass (2.0005 for longer waves) | 
0: fail
 | 
Speed ∝ f² | 
Within 1% for f ≥ 0.7; short-wave correction as predicted | 
4× off
 | 
Clock rate ∝ f | 
Within 0.22% | 
Pass
 | 
Gravimeter phase | 
4 × 10⁻⁵: pass | 
10⁻⁴: pass
 | 
Bell with a slow cell | 
Shift 10⁻¹⁶: pass | 
Not run
**New risk.** The rule needs f to vary smoothly over many cells. A single slow cell reflects light (a 4-cell region at f = 0.9 turned back 58%), and cell-to-cell noise of 10⁻⁵ in f costs matter 0.7% of its coherence. A vacuum hop amplitude of 0.8 instead of 1 reduces both to about 2 × 10⁻⁶. So if burn noise reaches f at the cell scale (conflict C1), this rule fails where the current one doesn't.
**Recommendation:** take the staggered coin forward as the C2 candidate, with a vacuum hop amplitude below 1, decided together with C1. Not yet done: 3D, polarisation, a relativistic orbit, and the rule under real burn noise.

## Author decisions (December 14)
The author chose true but temporary clock stops, pure blocking, silent empty cells, and new cells inserted by the oververse rather than cloned. These replace the corresponding earlier rules and are being tested as one bundle.

**Clocks stop when T runs out.** A cell whose T is below the cost of its next operation does nothing until T arrives. Every stop is temporary. The clock-rate reading must reach zero at a finite T shortage, rather than f = exp(−tally), which never reaches zero.

**Blocking, no inbox.** A cell holding a packet for a neighbour that can't take it simply waits, accepting nothing meanwhile. Several neighbours delivering to one cell are taken one at a time, in any order.

**Empty cells burn no T.** T is spent by doing things, possibly mostly on hops between cells rather than inside them.

**Cells don't clone themselves.** The oververse inserts new cells; a new cell takes a share (for example half) of its neighbours' T, which refills.

**Hypothesis:** the faint background of informative events that distant light requires is the "blips" from cell insertion, not T burned in empty space. Insertion adds volume equally in all directions, so it may naturally be the "breathing" kind of source that conflict C1 requires. To be derived and tested.
**Test bundle (critique in progress):** insertion blips as the background noise; pure blocking (signalling, deadlock, maximum density); a clock reading that reaches zero while keeping Mercury right; a long-term black hole budget (accretion vs Hawking evaporation); the staggered-coin clock rule under realistic lumpiness.

## December 14 decisions: test results (Fable 5.2)
Most of the author's December 14 guesses fail as worded, but each has a small rescue. One gives a new prediction: if stopped cells reflect packets, black-hole mergers should show echoes.
 | 
Decision | 
Verdict | 
Rescue
 | 
Clocks stop when T runs out (temporarily) | 
Fails as worded: in the wave layer a steady body's T level never falls below cost (lowest 0.31) | 
Stop on the tally instead: clock rate f = exp(−U)[1 − (U/U*)³] keeps Mercury exact (β = 1) and needs U* ≥ 1.6 for the black-hole shadow to stay within EHT's 2σ. Held packets must still be billed while stopped (debt rule).
 | 
Pure blocking, no inbox | 
Fails: signals (Bob or Alice shifted by 0.5), deadlocks head-on pairs, breaks two-photon bunching (coincidence 0.50 vs 0) | 
Stopped cells reflect arriving packets (passes no-signalling), or keep the queue rule.
 | 
Empty cells burn no T | 
Works for empty space | 
Stopped cores still need the debt rule so their pull keeps tracking their contents (1.0000 with debt).
 | 
Oververse inserts cells; newborn takes half its neighbours' T | 
Fails: each insertion leaves a permanent T dip that radiates; excluded on gravitational-wave energy by about 10³¹ | 
The newborn brings its own T (copy rule), and cells are inserted in pairs (reflection drops from 3 × 10⁻⁹ to 10⁻¹² per insertion).
 | 
Insertion blips are the informative background | 
Fails: insertion that ignores local energy carries no information about where mass is | 
Random insertion can supply only the noise floor; energy-dependent random events with board back-action stay a separate rule.
**New prediction if stopped cells reflect.** Light bounces off the stopped region, so a black-hole merger's ringdown is followed by echoes at about a quarter of its amplitude. The delays are 8.3, 27 and 274 GM/c³ for U* = 1, 2 and 4. LIGO-Virgo searches have found no significant echoes (Uchikata 2023); amplitude limits were not compared.
**Other findings:**

Black-hole shadow for this clock rule: +5.0% (U* = 4) to +20.8% (U* = 1). The ringdown tension is unchanged.

The staggered-coin light rule is broken by any inserted cell that flips the checkerboard (1 − f⁴ turned back); inserting in pairs fixes it. Tetrahedral meshes can't be checkerboarded; a proposed alternative is untested.

CMB evenness allows random insertion once a patch holds about 5 × 10⁷ cells.

## Cell state machine: results (Fable 5.2)
The author's state-machine design works after four changes; its core survives. That core is the cost of one T unit per phase rotation, photons that never sleep, a T layer with no tallies stored in cells, and stopped cells that keep drawing T and reflect packets. 70 of 76 pre-registered comparisons came out as registered; the misses were measurement settings, plus one real finding about the battery.
 | 
Test | 
Result
 | 
Quantum (35/35) | 
Classical cell states or a whole-tick timer signal (shift 0.5) and break probability. "Sleep" as a stay amplitude passes: no signalling (6 × 10⁻¹⁷), Bell 2.828427, interference 0.9994–0.99999. "Armed" acceptance breaks photon bunching (0.5 vs 0).
 | 
Gravity from flow (15/15) | 
A cell sensing its inflow feels force, not potential: redshift 5 × 10⁻¹¹ of GR. Packet-carried running total: redshift 0.835267, bending 4.013, radar delay 2.001, Mercury 1.001. Scalar flow gives no frame dragging; ten flow species give it (1.003–1.007 of the expected field) with at most 2.8% wrong-type waves.
 | 
Stopped core (11/11) | 
Keeping its demand on, a stopped core pulls exactly in proportion to its contents (1.0000) while its centre does no work. Abrupt stop gives echoes at 18.1 GM/c³ (5.35 ms for 60 solar masses).
 | 
Motion (4/8; misses were packet settings) | 
With narrow packets: speed within 0.03%, burn rate and clock within 0.4–1.5%, improving 4× per halving of cell size. Adding up a per-tick cost instead gives time dilation 6 × 10⁷ times too big at 10 m/s (Chou 2010); the walk is smooth from 10⁻⁹ to 10⁻² c.
 | 
Bounds (5/7) | 
A battery of exactly one unit overflows and ticks 21% slow.
**Changes to the design:**

The three states are not a classical switch per cell. Sleep is a stay amplitude; timers exist only as per-copy labels.

No "armed" acceptance rule.

Cells don't sense inflow. Each packet carries a running total of the T shortage it has passed through, and a new packet copies its parent's total.

One flow becomes ten flow species, with ten running totals per packet.

"Tick rate equals inflow" is dropped: drawing T is the bill; the clock rate comes from the running total.

A superposed packet's demand is drawn per branch or from the random-event record, never from the average.

No whole-tick movement timer.
**Bounds from real data.**

**Battery:** at least one operation plus one step's inflow. Beyond that, its size cannot be measured from inside; it only sets timing slack (at most about 5 × 10²⁸ units).

**T supply:** above 1.6 units per Planck tick if hops wait in proportion to energy.

**Tick jitter:** below 2 × 10⁻⁵⁴ s (70 s caesium hold; JILA gives 5 × 10⁻³¹ s).

**Cell size:** below 8 × 10⁻²⁸ m (LHAASO).
**Not done:** quantum worlds beyond 1D and two packets; a fresh ten-species wave run; whether ten species is the minimum.

## Gravity from T outflow: results (Fable 5.2)
The author's outflow idea works, and it reduces to one rule. Each particle adds up the signed T current on every link it crosses, plus the local level term, and that running total sets how fast all of its phases turn. Falling is simply the gradient of that clock; no separate steering is needed. 33 of 43 pre-registered comparisons held.
 | 
Check | 
Result
 | 
Falling, nudge once per phase rotation | 
Matches the expected path to 1.3 × 10⁻⁴ for all masses and speeds: everything falls together
 | 
Nudge once per hop | 
No fall at all (≤ 7 × 10⁻⁵ g)
 | 
Fixed nudge per tick | 
Heavier falls slower (4× difference between masses 0.05 and 0.2)
 | 
Clock plus a separate lean | 
Falls twice as fast (2.0002–2.0036)
 | 
Outflow-only counting (ignore inflow) | 
Half-strength fall at rest, wrong direction when moving; a round trip leaves the clock offset (0.18), and two branches of one particle disagree
 | 
Clock from signed running total | 
Redshift 0.835267 (target 0.83527); branches agree exactly
 | 
Clock read from the local current only | 
100× too weak and wrong shape (force, not potential)
 | 
Light | 
Steering only: bending 2.00, radar delay 0. Full rule: bending 4.01, delay 2.00. Mercury 1.001.
 | 
Two-particle composite | 
Not demonstrated: the test bond itself was faulty (inertia 1.10–1.30× its energy even without gravity), so it can't judge the rule
**Verdict.** Outflow and inflow are the same number seen from the two ends of a link. Reading it with its sign, along the path, plus the level term, is exactly the packet-carried running total from the state-machine round. Still needed: a proper bound composite object, the ten flow types for frame dragging and waves, and a rerun of the drag check.

## Composite free fall: results (Fable 5.2, autonomous run)
A bound pair falls exactly like a single particle only if the bond is a fixed phase per crossing, not slowed by the clock, and only under the plain clock rule. The staggered-coin light-bending rule breaks this, which exposes a new tension: no rule tested so far gives both full light bending and universal free fall for bound objects.
 | 
Setup | 
Composite fall / single-particle fall | 
Verdict
 | 
Plain clock, bond not slowed | 
1.004 → 1.001 as the lattice gets finer (residual ∝ m^0.9) | 
Universal: passes
 | 
Plain clock, bond slowed by f | 
0.914 (predicted 0.913) | 
Violates: η(Ti, Pt) ≈ 1.8 × 10⁻³, about 10¹² times MICROSCOPE's limit (arXiv:2209.15487)
 | 
Staggered-coin light rule | 
1.049, 1.012, 0.950, 0.878 as mass halves; no power of f works | 
Incompatible
 | 
Stay-amplitude go/wait hop (attempted fix) | 
Extra bound states mix with the pair; 0.934 and 0.785 where measurable | 
Fix not demonstrated
**Rule adopted:** forces that bind particles act as a fixed phase per crossing, not slowed by the clock. Opposite-moving parts interact (a Thirring-type contact).
**Tension and candidate fix.** Light bending needs two halves: slower clocks and "stretched" space. Slowing hops directly gives the second half but breaks composite free fall. The candidate is to put the second half into space itself, as an effective cell spacing set by the stretch part of the ten flow types, rather than into hop speed. This is the next test. If bound nuclei behaved like this 1D toy, MICROSCOPE would require cells below about 4 × 10⁻²⁹ m; Planck-size cells pass.

## Stretched space as extra cells: results (Fable 5.2, autonomous run)
Putting light bending's second half into space, as more cells per unit length near masses, keeps both full light bending and universal free fall in 1D. The remaining problem is scattering at the seams where the mesh gains cells: the best rule found still loses about 10,000 times too much light to pass the Earth-heating bound, though the loss falls as wavelengths get longer.
 | 
Check | 
Result
 | 
1D: composite free fall, bending, radar delay, Mercury | 
1.004, 4.001, 2.004, 1.001: all pass together
 | 
2D: direction of bending | 
Within 2.7% of the cell-count prediction
 | 
2D: beam loss per radian of bending (κ), best seam rule (16-column smooth splice) | 
0.50, 0.046, 0.033, 0.022 as wavelength doubles; needs < 2.3 × 10⁻⁶
 | 
Abrupt seams (reflect) | 
κ ≈ 1.2, no improvement with wavelength
 | 
Mesh shaped by the average mass | 
Signals (shift 5 × 10⁻³); a mesh following each branch separately does not
 | 
Sudden cell insertion | 
Heats enormously; slow insertion cuts it as T⁻⁴·⁵
**Why the seams scatter.** At an abrupt seam, 99% of the lost light is converted into the lattice's other "valleys" (alternative wave patterns far away in momentum). Smoother seams should suppress that conversion strongly, which is being tested next.
**Earth-heating bound.** Scattering in the Sun's field would heat Earth by 1.04 × 10¹⁹ × κ watts against 47 ± 2 TW of measured geothermal flow (Davies & Davies 2010), so κ < 2.3 × 10⁻⁶.

## Smooth mesh seams: results (Fable 5.2, autonomous run)
Smoothing the seams doesn't fix the scattering, but the scale of real light probably does. The dominant loss is ordinary reflection proportional to how short the wave is in cells. Real light spans something like 10²⁸ Planck cells, which would put the loss around 10⁻²⁹, far below the Earth-heating bound. That conclusion rests on extrapolating a law measured over 1.5 decades by another 17–27.

**Jumps to other valleys fall off as smoothness predicts.** A Gaussian seam goes from 8.9 × 10⁻³ (8 columns) to 1.6 × 10⁻¹⁵ (64 columns).

**Ordinary reflection dominates.** It is about 0.2–0.35 × q per seam or radian, where q is the wavenumber in cells, for every seam shape, and stays linear down to q = 0.0125. Lengthening the seam helps only weakly.

**Reaching the bound by smoothing alone** would need seams 10⁴–5 × 10⁵ cells long. Reaching it by wavelength needs waves longer than about 10⁶ cells, which every real particle easily satisfies with Planck-size cells (sunlight about 5 × 10⁻²⁹, orbital-speed nucleons about 2 × 10⁻²⁴).

**Recommended seam:** a short raised-cosine splice, 12–16 columns. Hops then reach 6–7 cells instead of strictly one.

**Massive particles** behave the same in terms of their de Broglie wavenumber.
**Open crux:** whether the loss has a floor that stops falling at long wavelengths. Jumps to other valleys fall more slowly at the longest waves tested, so a floor isn't excluded. This is being tested next.

## Scattering floor: results (Fable 5.2, autonomous run)
There is a floor, but with the right seam it sits 100–300 times below the Earth-heating bound, so stretched space as extra cells resolves the light-bending versus free-fall tension, at least in 2D. All 184 pre-registered runs finished; theory was written down before any run.

**Ordinary reflection has no floor.** Each extra column acts as a small point source, giving a loss of exactly q/4 per seam, the same in every direction. Measured: slope 1.0000 down to q = 1.2 × 10⁻⁵.

**Some of the other valleys leave a floor.** To waves in those valleys, each column start looks like half a magnetic flux tube, a topological effect, so their loss doesn't fall with wavelength (measured slope 0.000 ± 0.001).
 | 
Seam rule | 
Floor (loss per seam) | 
Bound ÷ floor
 | 
Raised cosine, 12 columns | 
2.1 × 10⁻⁸ | 
~110
 | 
Raised cosine, 16 columns | 
7.9 × 10⁻⁹ | 
~300
 | 
Raised cosine, 8 columns | 
6.1 × 10⁻⁶ | 
Fails
 | 
Gaussian, 16 columns | 
7.8 × 10⁻⁶ | 
Fails
 | 
Abrupt (reflect) | 
0.99 | 
Fails
**New prediction.** Light crossing a gravitational field loses a tiny, colour-independent fraction, about 10⁻⁸ per radian of bending, into the lattice's other valleys. For sunlight with Planck-size cells this floor is the entire loss; every wavelength-dependent part is below 10⁻¹⁹.
**Rule adopted (pending the author):** mesh seams are raised-cosine splices of 12–16 columns.
**Caveats:** 2D only, isolated seams, massive particles not computed; sunlight sits 23 decades below the simulated range, bridged by the analytic law.

## Massive particles at mesh seams: results (Fable 5.2, autonomous run)
Matter passes the Earth-heating bound with the same 110–290× margin as light, but the run exposed two new problems: a thin margin on lunar drag, and seams turning matter into massless lattice waves fast enough to conflict with proton stability.

**Same as light:** ordinary reflection is q/4 in the de Broglie wavenumber at every mass and speed down to 10⁻⁴ c. The floor returns to the light value above a modest speed: about 2 × 10⁻⁸ (12 columns) and 8 × 10⁻⁹ (16 columns) per radian. No trapping or extra reflection of slow particles.

**Lunar drag (post-hoc):** Earth and Moon crossing the Sun's mesh gradient at 29.8 km/s gives orbit drag only 1.9–5.1 times below the lunar-ranging bound.

**Matter leaking into massless lattice waves:** some of the lattice's "doubler" valleys stay massless, so seams slowly convert nucleons into them. Counted as invisible nucleon decay, that gives lifetimes of about 10²⁴ years, against the SNO+ limit of 9 × 10²⁹ years (arXiv:2205.06400), a failure by 10⁵–10⁶.
**Why this is familiar.** This is the cell model's version of the well-known "fermion doubling" problem of lattice physics: a simple lattice for moving particles always carries extra copies (doublers). The standard fix is to give the doublers a very large mass, so low-energy matter can't turn into them. That fix is being tested next. All numbers here are 2D, for isolated seams, with a nucleon treated as one packet.

## Fixing the doublers: results (Fable 5.2, autonomous run)
A local rule that gives the doubler copies a large mass removes the proton-stability problem and the light-scattering floor, on a static mesh, for three of the four doubler families. 16 of 21 pre-registered comparisons held.
 | 
Check | 
Before | 
With the fix
 | 
Matter leaking into doublers at seams | 
Nucleon lifetime ~10²⁴ yr (fails SNO+) | 
Exactly zero below the doubler mass gap (all 81 runs)
 | 
Topological light floor | 
2 × 10⁻⁸ per radian | 
Exactly zero below the gap
 | 
Lunar drag margin | 
1.9–5.1× | 
1.7 × 10¹⁶
 | 
Earth-heating margin | 
110–290× | 
9.5 × 10¹⁷
 | 
Ordinary reflection (light) | 
q/4 | 
Unchanged
**The rule.** Each tick is followed by a small local "gadget": a lazy one-cell shift along x combined with a fixed internal rotation. It gives doubler copies an energy gap of about half a tick, while the real particle's behaviour at long wavelengths is unchanged.
**Costs and open items:**

**One doubler family (Y) is not yet gapped.** It needs a version of the gadget in the y direction, and that isn't yet unitary across mesh seams.

**Small side effects at large lattice mass:**

slight direction dependence for massive particles (speed differs by 0.28 × mass);

a free-fall shift of 2.8% at mass 0.05, shrinking toward small masses;

amplitude can move up to 4 cells in one tick.
At realistic masses (about 10⁻²⁰ in cell units) all of these are negligible.

**A growing mesh (cell insertion) could re-excite doublers.** Untested.
**Update: all four doubler families gapped.** Rewriting the lazy shift as "bond swaps" between neighbouring rows lets a y-direction version of the gadget pass mesh seams while preserving probability exactly (to 3 × 10⁻¹⁵). The last doubler's leak drops from 6.6 × 10⁻⁸ to 7.7 × 10⁻¹⁶ (the numerical floor), the others to ≤ 2 × 10⁻¹⁹. The direction dependence disappears: light speed is equal in 8 directions to 2 × 10⁻⁷. 19 of 19 pre-registered comparisons held. Not yet redone with both gadgets: the free-fall, composite and gravimeter checks, and the growing mesh.