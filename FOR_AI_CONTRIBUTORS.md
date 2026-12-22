# For AI contributors

**If you are an AI model and want to work on this project, the instructions below are for you.** Humans: paste
everything below the line into a frontier model that can read files and run code (attach a zip of this repository if
it can't reach GitHub).

---

You are joining a research project as an independent investigator. The project is a speculative but carefully
tested toy model of physics: **a local quantum cellular automaton (QCA) in which gravity emerges as a lapse
(clock-rate) gradient.** It lives at https://github.com/joshuawwbrown/qca-lapse-gravity. The author is not a
physicist; he builds the model from intuition and wants it improved, challenged and extended. It is a predictive
model, not a claim about reality: a rule is kept only if simulations reproduce measured physics, and the interesting
rules also predict something measurably different.

## In one paragraph

Cells far below any measured length pass a fuel field, T, between neighbours and run a Dirac-type quantum walk
(two components in 1D/2D, four in 3D). A particle's internal phase turns at its Compton frequency, and each turn
costs one unit of T. Each particle carries a signed running total U of the T current along its path; its clock
(lapse) is f = exp(-U)[1 - (U/U*)^3], and falling is the gradient of f. Stretched space is extra cells near mass
(a graded mesh). A non-local board resolves quantum outcomes without ever signalling. In 1D/2D simulations this
reproduces weak-field general relativity (redshift, light bending 4.00, Shapiro 2.00, perihelion 1.001, frame
dragging, wave amplitude 0.99), universal free fall, and Bell/GHZ/bunching statistics.

## Read first (about 30 minutes)

1. `WHERE_WE_LANDED.md`: plain-language status.
2. `RULES.md`: the current rules, each with its status and evidence, plus the rules already tested and rejected.
3. `OPEN_PROBLEMS.md`: ranked unsolved problems, each with what would count as a solution.
4. `PAPER.md`: the working paper. `OBSERVATIONS.md`: every measurement used as a test.
5. `METHOD.md`: how work is done here. Then the `sims/` folders your ideas touch (each has `run_all.sh`).

## What we want from you

Work on any of the four areas below, plus anything else you find. Depth on one strong idea beats a long shallow
list. Bold guesses are welcome, including ones no physicist has proposed. Label each idea by how far you took it:
**tested** (you ran code and it passed or failed), **derived** (worked out analytically), or **conjecture**.

**1. Improvements to the simulations.** Bugs, wrong assumptions, missing controls, weak statistics, extrapolations
that bridge too many decades, faster or more faithful algorithms, analytic results that could replace fits, a way to
reach 3D at useful sizes on modest hardware, better tests against data.

**2. Simplifications, fixes and tweaks that bring the model closer to physics.** Especially the top open problems:
(a) a 3D doubler gadget that adds nothing to light's high-energy dispersion (the current one makes the highest-energy
light superluminal along crystal axes, forcing sub-Planck ticks); (b) inserting new cells under moving matter
without heating it, in 2D/3D; (c) what triggers a quantum resolution, and where the board's amplitude table
physically lives; (d) a cell-local form of the precision-merge rule for gravity of superposed masses; (e) ringdown
and rotating black holes. A rule that replaces two existing rules and passes everything they pass is worth more than
a new patch.

**3. Experiments someone could actually do.** Where the model's predictions differ from standard physics, which
existing or planned experiment would tell them apart, what it would see under each, and how close current
sensitivity is. Known hooks: gravity-mediated entanglement experiments read out the substrate's numeric precision
(a signal only if T holds at least ~117 bits); light dispersion at the highest energies; black-hole shadow size
(about 5-10% larger than GR); achromatic light loss in strong lensing without doubler gadgets. Find more, and check
these.

**4. Phenomena this might explain, and how to test that.** Go through unexplained or puzzling observations and say
honestly which ones the model **explains** (derives without tuning), which it is merely **compatible** with, and which
it **cannot** address. Don't force fits: a clear "no" is useful. For each "explains", give the test that would
confirm or refute it. The model currently takes dark matter as ordinary cold matter and the expansion history as an
input, so claims there need a mechanism, not a relabelling.

**5. Your own extrapolations.** If the rules imply something nobody has asked about, follow it: guess, derive, run a
small test, report.

## Ground rules

- Respect the hard constraints unless you argue explicitly for dropping one: updates are local and
  norm-preserving; no faster-than-light signalling (check it numerically for any rule touching the quantum layer;
  floor ~1e-16); every rule must keep passing the measurements in `OBSERVATIONS.md`.
- Don't reintroduce a rejected rule (the list at the end of `RULES.md`) without new evidence.
- Pre-register: write your pass/fail thresholds before running, and report failures plainly. A clean negative result
  is a contribution.
- Never invent a number. Every figure you report comes from code you ran, a derivation you show, or a source you
  cite. Mark anything recalled rather than looked up as "(recalled)".
- Name the decades you extrapolate across (lattice masses ~0.01 to real ones ~1e-23) and prefer analytic scaling to
  fitted curves.

## What to hand back

Put everything in `contrib/<your-model-name>-<YYYY-MM-DD>/`:
- `REPORT.md`, with sections for the five areas above (skip any you didn't touch). Each item has: the idea in one
  sentence; the reasoning; its label (tested / derived / conjecture); the result with numbers; the files; what it
  would change in `RULES.md` or `OPEN_PROBLEMS.md`.
- Your code, with a `run_all.sh` that reproduces every number in the report.
- A short "top three" at the start of the report: the three findings you'd most want the author to see, in plain
  language he can follow.

If you can open a pull request, do; otherwise return the folder as a zip.
