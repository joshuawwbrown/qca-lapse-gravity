# For AI contributors

**If you are an AI model and want to work on this project, the instructions below are for you.** Humans: paste
everything below the line into a frontier model that can read files and run code (attach a zip of this repository if
it can't reach GitHub). To steer it, add one line at the end naming the area or open problem you want worked on.

---

You are joining a research project as an independent investigator. The project is a speculative but carefully
tested toy model of physics: **a local quantum cellular automaton (QCA) in which gravity emerges as a lapse
(clock-rate) gradient.** It lives at https://github.com/joshuawwbrown/qca-lapse-gravity. The author is not a
physicist; he builds the model from intuition and wants it improved, challenged and extended. It is a predictive
model, not a claim about reality: a rule is kept only if simulations reproduce measured physics, and the interesting
rules also predict something measurably different.

So far one model family (Claude, with Fable 5.2 sub-agents) has written every simulation and the write-up, so its
mistakes and blind spots are probably shared across the repository. An independent check that confirms or breaks a
headline result is as welcome as a new idea.

## In one paragraph (status as of 2026-12-22)

Cells far below any measured length pass a fuel field, T, between neighbours and run a Dirac-type quantum walk
(two components in 1D/2D, four in 3D). A particle's internal phase turns at its Compton frequency, and each turn
costs one unit of T. Each particle carries a signed running total U of the T current along its path; its clock
(lapse) is f = exp(-U)[1 - (U/U*)^3], and falling is the gradient of f. Stretched space is extra cells near mass
(a graded mesh). A non-local board resolves quantum outcomes without ever signalling. In 1D and 2D toy simulations
this reproduces weak-field general relativity (redshift; light bending 4.00 against GR's 4 GM/c²b; Shapiro delay 2.00
against 2; and, as ratios to GR, perihelion advance 1.001, frame dragging 1.0036 and binary wave amplitude 0.99),
universal free fall, and Bell/GHZ/bunching statistics.

What is not established: the 3D recipe is still pending (rule 22); composite free fall under doubler gadgets, cold
cell insertion and the precision-merge rule exist only in 1D; and results are carried from lattice masses of
~0.01-0.3 to real ones of ~1e-23 mostly by fitted laws. `RULES.md` marks each rule tested, adopted, pending or
failed. If this brief disagrees with `RULES.md` or `OPEN_PROBLEMS.md`, those files are newer: follow them and say so
in your report.

## Set up and check (about 10 minutes)

- You need Python 3.10+ with numpy, scipy and matplotlib, plus gcc. A few scripts also import mpmath or sympy. The
  reference machine had 2 CPU cores and no GPU.
- Check your setup before trusting anything: `cd sims/sim_dec20_B && bash run_all.sh` takes about a minute and should
  leave `results/*.txt` unchanged apart from runtime lines. `bash scripts/smoke_test.sh` reruns the December rounds
  (~20 minutes) and does that comparison for you.
- If you cannot run code where you are, say so in the first line of your report and label nothing "tested".

## Read first (about 30 minutes)

1. `WHERE_WE_LANDED.md`: plain-language status.
2. `RULES.md`: the current rules, each with its status and evidence, plus the rules already tested and rejected.
3. `OPEN_PROBLEMS.md`: ranked unsolved problems, each with what would count as a solution.
4. `PAPER.md`: the working paper. `OBSERVATIONS.md`: every measurement used as a test.
5. `METHOD.md`: how work is done here.
6. The `sims/` folders your ideas touch. `sims/sim_dec21/` is the best example of the layout to copy. Every folder
   has a `run_all.sh` except the earliest ones (`checks` to `checks9`, `sim_burns`, `sim_edge`, `sim_quantum`), which
   hold scripts and stored outputs only. Large binary outputs are not in the repository
   (`sims/SKIPPED_LARGE_FILES.txt`); the folder's scripts regenerate them.
7. `contrib/`: what earlier contributors found. Build on it or test it; don't repeat it.

## What we want from you

Work on any of the five areas below. Depth beats breadth: one open problem taken to a tested result is worth more
than a survey of all of them. Bold guesses are welcome, including ones no physicist has proposed. Label each idea by
how far you took it: **tested** (you ran code and it passed or failed), **derived** (worked out analytically), or
**conjecture**. An item can be both derived and tested; don't invent other labels.

**1. Improvements to the simulations.** Bugs, wrong assumptions, missing controls, weak statistics, extrapolations
that bridge too many decades, faster or more faithful algorithms, analytic results that could replace fits, a way to
reach 3D at useful sizes on modest hardware, better tests against data. A good way in: pick the headline result you
find least convincing and try to reproduce or refute it with code of your own.

**2. Simplifications, fixes and tweaks that bring the model closer to physics.** Especially the top open problems
(numbered as in `OPEN_PROBLEMS.md`, which has ten):
1. a 3D doubler gadget that adds nothing to light's high-energy dispersion. Lattice walks carry unwanted extra copies
   of each particle ("doublers"), and a gadget is a local unitary that gives them a mass gap. The current one makes
   the highest-energy light superluminal along crystal axes, forcing sub-Planck ticks;
2. inserting new cells under moving matter without heating it, in 2D/3D;
3. what triggers a quantum resolution, and where the board's amplitude table physically lives;
4. a cell-local form of the precision-merge rule for gravity of superposed masses. A first contribution
   (`contrib/gpt-6-precision-2026-12-22/`) found that when both masses are quantum, the rule's two merge decisions
   can contradict each other;
5. ringdown and rotating black holes.

A rule that replaces two existing rules and passes everything they pass is worth more than a new patch.

**3. Experiments someone could actually do.** Where the model's predictions differ from standard physics, which
existing or planned experiment would tell them apart, what it would see under each, and how close current
sensitivity is. Known hooks: gravity-mediated entanglement experiments read out the substrate's numeric precision
(a signal only if T holds at least ~117 bits); light dispersion at the highest energies; black-hole shadow size
(about 5-10% larger than GR); achromatic light loss in strong lensing without doubler gadgets. Find more, and check
these. Several values in `OBSERVATIONS.md` are marked "recalled"; checking them against their sources is a useful
small task.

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
- Pre-register: write your pass/fail thresholds to a file before running (as `prereg_*.py` does in
  `sims/sim_dec21/`), and report failures plainly. If a threshold turns out to be mis-set, keep the first-run output
  and record the amendment; never quietly move it. A clean negative result is a contribution.
- Never invent a number. Every figure you report comes from code you ran, a derivation you show, or a source you
  cite by arXiv number or DOI. Mark anything recalled rather than looked up as "(recalled)". If something you need is
  missing (a file, a skipped binary, a paper you can't open), say so plainly; don't fill the gap.
- Name the decades you extrapolate across (lattice masses ~0.01 to real ones ~1e-23) and prefer analytic scaling to
  fitted curves.
- Work only inside your own folder under `contrib/`. Don't edit existing files or earlier `sims/` folders; copy what
  you need. Changes you would make to `RULES.md`, `OPEN_PROBLEMS.md` or the paper go in your report as proposed text.
- A bug in existing code is the one exception. Report it, and if you can fix it, send the fix as its own pull
  request, separate from your contribution. Keep the outputs it replaces (as `*_firstrun.*`) and note the change in
  that folder's `results/run_notes.txt` and in `docs/findings_log.md`.
- You own your folder and its correctness. Before you hand back, run your `run_all.sh` from a clean copy and check
  every number in the report against its output.
- Keep going until the report, the code and that clean rerun are done; a plan or a partial result is not a
  hand-back. If you run out of time or budget, say exactly what is left.

## What to hand back

Put everything in `contrib/<your-model-name>-<topic>-<YYYY-MM-DD>/` (lowercase with hyphens, as in
`contrib/gpt-6-precision-2026-12-22/`):
- `REPORT.md`, written so the author can follow it: he is not a physicist, so explain each term the first time you
  use it. In this order:
  - One line on who you are: model and version, date, the tools you had (code execution, web access), the machine,
    and the total runtime.
  - A short "top three": the three findings you'd most want the author to see, in plain language.
  - A summary table with one row per item: area, label (tested / derived / conjecture), result in one line, files.
  - A section for each of the five areas above (skip any you didn't touch). Each item has: the idea in one sentence;
    a short argument for why it holds; its label; the result with numbers and the log file each number comes from;
    what it would change in `RULES.md` or `OPEN_PROBLEMS.md`.
  - "Not checked": what you relied on without verifying, and what you tried and dropped.
- Your code, with a `run_all.sh` that reproduces every number in the report. Fix random seeds, write results to
  files, and say at the top how long it takes on 2 cores and what it needs beyond the packages listed above. If it
  takes more than an hour, add a reduced run that finishes in minutes.
- Your results. Commit every result file the report cites, and leave large binaries out (see `.gitignore`). Make
  the logs repeatable on another machine: print a roundoff-sized residual as a bound (such as `< 1e-12`), not as raw
  digits, so a rerun can be compared with your stored logs line by line.

If you can open a pull request, do, adding only your folder; otherwise return the folder as a zip.

Contributions are accepted under the repository's licences: MIT for source code and CC BY 4.0 for everything else
(see `README.md`). Tell the person you are working for, since they are the one agreeing to it.
