# Plan I: author's Dec 14 decisions - test bundle

## Author decisions (Dec 14)
- Clocks reach a true stop when a cell's T is below the cost of its next operation; every stop is temporary
  (T eventually arrives). Replace f = exp(-tally) near exhaustion with a reading that reaches zero at finite
  tally (true local freeze), keeping beta = 1 in the weak field.
- Blocking, no inbox: a sender holding a packet waits until the receiver can take it; while waiting it accepts
  nothing. If several neighbours want to hand packets to one cell, it takes them one at a time; order should not
  matter to statistics.
- Empty cells burn no T. T is spent by doing things; most cost may be in hops (sending to the next cell) rather
  than in-cell computation. Any vacuum cost must be far below a photon hop.
- Cells do not clone themselves: the oververse inserts new cells (a central process). A new cell takes a share
  (e.g. half) of the T of the cell(s) it is inserted beside; neighbours refill it.
- Hypothesis: the informative background events (regime G floor) are the "blips" from cell insertion, not T burns
  in empty cells. Note: insertion is isotropic volume creation, so it may naturally be a "breathing" source (the
  only C1 survivor). Per-cell insertion interval today ~4.8 Gyr (rate ~6.6e-18 /s per cell); regime-G window at
  R0 = 1e-7 m is lambda = 1.8e-23 to 1.3e-16 /s - the mapping between the two is NOT established; derive it.

## Tests
1. Insertion blips as the informative background: derive the noise statistics of oververse insertion with T
   splitting and refill (amplitude, spectrum, correlation length, isotropy); map to the regime-G (R0, lambda)
   parameters; check against the window, the C1 gravitational-wave bounds (breathing? GR-like energy?), the
   no-signalling requirement (does insertion noise carry back-action on the board, or does a separate rule need
   to?), and CMB evenness limits for the T dips.
2. Blocking: implement pure blocking (no queue memory beyond the blocked packet itself) in the board engine with
   per-cell T; test no-signalling (Bob shift < 1e-9) with packets longer than one tick, order-independence of
   statistics when several neighbours deliver to one cell, maximum-density emergence in the jam setup, and
   compare with the earlier merge (fails) and queue (passes) rules.
3. Clock reading with a true zero: choose f(tally) reaching zero at finite tally with beta = 1, gamma = 1;
   recompute the strong-field numbers (shadow, ISCO, ringdown) and the frozen-core behaviour (C3) with temporary
   stops.
4. Black-hole long-term budget: with the model's edge rule calibrated to Hawking's formula, the accretion rate
   needed to keep a black hole of mass M from shrinking (from the CMB and other inflow), and lifetimes. Standard
   physics: Hawking temperature ~6e-8 K (Msun/M), so holes above ~4.5e22 kg are colder than the CMB and grow.
5. Staggered-coin clock rule (C2) under realistic cell-scale lumpiness from insertion and blocking.

## Version 2 after Fable critique (overrides above; scratch checks in /tmp/critique/). Order 2, 1, 3, 5, 4.
- Test 2 (blocking), most decisive: run on the stored two-time-bin Bell setup with three variants: blocking per
  configuration, blocking keyed on "cell holds any amplitude", and the earlier queue rule. Exempt T flow from
  blocking. Measure Bob-side AND Alice-side statistics, plus a two-photon splitter row; check deadlocks (head-on
  pairs, blocked shells). Pre-registered: per-configuration blocking merges time bins (Bob 0.5 -> 1.0);
  amplitude-keyed shifts Alice by 0.5; only the queue passes.
- Test 1 (insertion blips): treat floor, information content and back-action as separate requirements. Run both
  random and scheduled insertion, rate independent of local energy. Compute blip multipoles for a T-split
  insertion (monopole deficit?) and for a breathing version; map to lambda*R0^3. Pre-registered: monopole blips
  give slope -3 and are excluded by sim_c1 (>= 7e16 critical); breathing blips give slope +1 and need ~600 kg of
  T moved per Planck-cell blip. Reconcile T split with the stored newborn-copy rule (report both).
- Test 3 (true zero): f family f = exp(-U)[1 - (U/U*)^p], p >= 3 (keeps beta = gamma = 1); table of shadow/ISCO
  vs U*, p. Stopped-cell behaviour: compare hold, reflect, queue; compute echo delay for the reflect case
  (8.3, 27, 274 GM/c^3 at U* = 1, 2, 4) against O3 echo searches (https://arxiv.org/abs/2309.01894). Note the stop
  condition compares T with packet cost, so it is energy dependent.
- Test 5: parity slip reflection 1 - f^4 in 1D and 2D only (rule A needs a two-colouring; tetrahedral meshes have
  triangles - say so, propose a mesh definition if cheap).
- Test 4: replace with the stopped-core pull measurement (does a stopped core's pull stay proportional to its
  content under the debt rule with the wave layer).

Pre-register thresholds; new work in /home/claude/sim_dec14/; don't break existing simulators; 2 cores.
