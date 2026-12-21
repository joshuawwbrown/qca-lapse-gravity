# Plan B: quantum board simulator (2D)

## Goal
Test whether the author's "open questions travel in packets, only resolutions are broadcast" design
reproduces standard quantum results: beam splitting, interference, decoherence, and Bell violations
without faster-than-light messaging.

## Design under test
- 2D square lattice of cells (Lorentz invariance is not under test here). Light-speed hops: one cell per tick.
- Packet = photon-like token: position, direction, polarisation angle (when needed), complex amplitude,
  and a tag listing the open question IDs it depends on plus its branch label in each.
- Every allowed outcome happens: a beam splitter cell turns one copy into two (transmitted/reflected)
  with amplitudes from a 2x2 unitary; same question ID, different branch labels.
- One slot per alternative: a cell can hold several copies that are alternatives of the same question.
- Same-question copies arriving in the same cell on the same tick with the same direction merge:
  amplitudes add (interference), and the branch structure is simplified.
- Question object: holds the joint amplitudes over its live branches (sparse). For a single photon this
  is one amplitude per path; for an entangled pair it is a 2x2 table over (A side, B side). Packets hold
  a pointer to their question and their branch label. (Per-packet scalars alone cannot represent
  entangled pairs; the critique should check whether this is the minimal honest representation.)
- Resolver rule: a question resolves when a copy reaches a detector (an untagged packet or cell that
  records which way it went). Outcome drawn with probability |amplitude|^2 over the live branches,
  conditioned on anything already posted.
- Board: the first resolution posts (question ID, outcome, measurement direction or angle). Other
  copies read the board on their cell's next tick: losing branches are deleted, the joint table is
  conditioned on the posted outcome. Entry wiped when all copies have checked in.
- Oververse ordering: resolutions are processed in a definite global order (the hidden frame).

## Tests
1. Beam splitter: 50/50 and 90/10 splitters, 10^5 photons: detector frequencies match |amp|^2.
2. Mach-Zehnder interferometer: sweep a phase shifter in one arm; detector rate follows cos^2.
   Add a which-path marker (the copy in one arm touches an untagged environment packet, which resolves
   it): fringes vanish. Partial marker: visibility drops accordingly.
3. Bell / CHSH: a source emits a polarisation-entangled pair; polarisers at angles a, a', b, b' on two
   sides at different distances (so either side may resolve first). Expect S = 2*sqrt(2) within
   statistical error; Bob's marginal statistics independent of Alice's setting (no signalling);
   results independent of which side resolves first.
4. Optional: three-party GHZ correlations.
5. Cost metrics: peak board size, peak copies per question, total copy-ticks, time from first
   resolution to board wipe.

## Revisions after Fable critique (these override the sections above)
1. Amplitudes live only in the question object: a sparse joint state vector over the joint labels of
   all its packets. Packets hold a pointer and their label. Polarisation is a complex 2-component label.
2. A resolver projects only what the detector measures (click/no click at that cell, or that photon's
   polarisation in the detector's basis). All other branches stay coherent. The literal "draw over all
   live branches" rule is kept only as an ablation (it fails the nested interferometer and signals).
3. Merge only when the whole joint label matches: cell, tick, direction, polarisation, and the labels of
   every other packet in the question. Prune amplitudes below a stated tolerance (e.g. 1e-12).
4. When packets of two questions interact, merge the questions (tensor product of their tables).
5. Markers entangle rather than resolve. A "detector" is defined explicitly (an absorbing cell that
   records click/no-click). Test the quantum eraser: post-selecting the marker in the diagonal basis
   must restore visibility.
6. Board reads are atomic, before any resolve or interaction. Include an equal-distance Bell run where
   both sides resolve on the same tick.
7. Write an independent matrix (state-vector) reference for every test, separate from the engine.
   Fix pass thresholds beforehand. Enumerate outcome probabilities exactly as well as sampling.
   Run ablations that should fail: no board, per-packet scalars only, literal resolver, loose merge.
8. No-signalling: check Bob's full local statistics (including an interferometer on his side) against
   Alice's setting, whether she measures at all, and timing. 10^5 pairs per setting.
9. Tests that can fail: nested interferometer; quantum eraser and delayed-choice eraser; partial
   marking (visibility = marker overlap); Hong-Ou-Mandel (expect failure with distinguishable packets;
   if so, report what bosonic symmetrisation would need); GHZ in all six resolution orders (required);
   unequal arm lengths; entanglement swapping.
10. Cost metrics: non-zero amplitudes and packets per question; open questions over time under a steady
    source; question lifetimes including photons never detected; growth against environment density
    and scattering count (polynomial or exponential); board reads per tick.
11. Define lattice edges (absorbing), fix seeds, write the tick order as pseudocode in the report.
    State plainly that a Bell violation shows correct code, not a validated design.

## Deliverables
Scripts in /home/claude/sim_quantum/, plots (splitter stats, fringe curves with and without marker,
CHSH table), and a short report with numbers and a list of design choices that turned out necessary.
