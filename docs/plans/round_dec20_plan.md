# Round Dec 20 plan (Joshua authorised: run tests A and B, then the Dec 15 queue, then "where we landed" + paper/repo)

Model core as of rev 54 of the spec (artifact 71b7cccf-8c48-4b8f-af66-b9c83009f8c8) and /home/claude/plans/interesting_findings.md
items 1-10: coin quantum walk (coin angle m*f per tick, f = exp(-U), U a packet-carried signed running total), T cost one
unit per phase rotation, unslowed bond phase per crossing for composites, stretched space = extra cells (graded mesh,
density f^-2 per axis) with 12-16 column raised-cosine splices, Wilson-type bond-swap gadgets in x and y gapping doubler
valleys H/X/M/Y. Non-local board resolves outcomes (rule (i): outcome fixed at posting), never signals.
Earlier result (sim_tenflow M4a): a mesh sourced by the MEAN mass of a superposed source lets Alice signal to Bob (5e-3 at
U0 = 0.04, second order in U); a mesh per branch does not.

Process: this plan -> Fable critique -> V2 -> builds (one at a time, 2 cores) -> review -> spec + findings.
Everything pre-registered (thresholds file written before runs); first-run outputs kept if anything is corrected.
New folders: /home/claude/sim_dec20_A, sim_dec20_B, sim_dec20_C (regressions + insertion), sim_dec20_E (3D).
Do not modify existing simulators (copy what you need).

## Test A: clock precision (Joshua: "is it integers at some base level? do we see jagged edges?")
Mostly arithmetic plus a small walk demo. Tick = Planck time unless stated; also give results as a function of tick length
because the cell bound is only < 8e-28 m.
A1 Integer delay counter for motion ("hop every N ticks"): allowed speeds c/N. Compare with measured speeds: LHC protons
   (1 - v/c ~ 1e-8), highest-energy cosmic rays (gamma ~ 3e11), neutrinos, slow atoms. Expected: falsified near c.
A2 Fractional accumulator (Bresenham/DDA: add a b-bit fraction per tick, act on overflow) for both the phase clock
   (coin angle m f per tick) and any motion counter. Two variants:
   (i) rounded increment (no carry): long-run rate is off by up to 2^-b per tick -> mass shift, and because f differs
       with height and particle, a non-universal redshift/free fall. Bound b from MICROSCOPE (eta 2.7e-15), clock
       redshift tests (JILA mm, Al+ clocks ~1e-18), electron mass precision, mass ratios (proton/electron 1e-10).
   (ii) carry (error diffusion): long-run rate exact for rational ratios; only tick-scale jitter. Then bits are set by
       how finely the RATE itself must be specified: give bits needed per particle state.
   Electron: Compton angular frequency * t_P ~ 4.2e-23 rad per tick.
A3 Small 1D walk demo (scaled: use large lattice mass but few bits, e.g. b = 8..24) showing: rounded coin angle in a
   gravity theater gives particle-dependent fall (eta vs b, slope -1 in log2) while the carry rule gives eta at the
   floating-point floor. Extrapolate scaling to real masses and state the bit requirement.
A4 Bound states: hydrogen-like integer ratios come from standing waves; check in the 1D toy that a bound state in a
   well gives integer-n-like spectrum (optional, skip if no time).
Deliverable: table "what jaggedness would look like, where, and the current bound", plus the bit budget.

## Test B: gravity of a mass in superposition (Joshua's question; the model must choose a rule)
Rules for what sources the T layer / mesh when the source is in superposition of places L and R:
 R1 mean field (weight split).
 R2 per-branch (quantum T): the T layer carries one version per live branch, but only where versions differ (a bubble
    growing at c from the split); versions merge when they become identical again.
 R3 cost-triggered resolution: the board resolves the source when keeping two T versions costs more than a threshold
    (cost ~ gravitational self-energy of the difference E_G, Diosi-Penrose shape; rate lambda = E_G / (hbar kappa)).
 R4 follow-the-outcome: classical T sourced only by the branch that will be realised.
 R5 settled-only: superposed matter sources T from its last resolved position until it is resolved.
 R6 precision merge (new, links to A): T stored at fixed precision; versions identical to within one precision unit are
    one version. Check that tiny sources still add up (needs carry/error diffusion or it breaks linearity: N small
    masses must gravitate N times as much).
B1 No-signalling theater (reuse sim_tenflow M4a design, entangled with Alice's qubit; Alice chooses Z or X): which rules
   let Alice shift Bob's statistics? Expected: R1 signals, R2 doesn't, R3 (depends whether resolution is triggered by
   Alice's choice), R4 (needs a basis fixed before Alice chooses: test with Bell pair), R5 likely signals, R6 check.
B2 Joshua's symmetric split: heavy source superposed at +-d, test mass at centre. Predict for each rule: test-mass kick,
   spread, purity / entanglement with the source, source interference visibility after recombination.
   R1: no kick (pulls cancel). R2: test mass in superposition of left/right kicks, entangled. R3/R4/R5: one random kick
   (or none). Then scale to real numbers: QGEM/BMV proposals (m ~ 1e-14 kg, dx ~ 10-100 um, ~ seconds), the current
   superposition record (~1e-22 kg, check: arXiv / Nature Jan 2026 sodium clusters), and the "planetoid".
B3 Cost of R2: size of the version bubble, whether versions re-merge when the source recombines, and the which-path
   information carried away by radiation (gravitational bremsstrahlung in the toy) -> source decoherence vs mass and
   timing. This is how R2 makes big things look classical without collapse. Give real-number estimates: electron/
   molecule interferometers (must keep visibility), planetoid (decoheres instantly).
B4 R3 parameter window against data: molecule/cluster interferometry must survive; Gran Sasso spontaneous-radiation
   bound on Diosi-Penrose (Donadi et al. 2020); levitated-particle heating bounds. State allowed kappa range (or none).
B5 Page & Geilker 1981 (gravity followed the realised outcome of a quantum random choice, not the average) as a check:
   which rules pass.
Deliverable: a table rule x (signals? symmetric split prediction, passes data?, storage cost), and a recommendation.

## C: Dec 15 queue part 1 - regressions with both doubler gadgets (x and y bond-swap gadgets, rho = 0.3)
C1 Free fall universality (outflow/K-style and tenflow M1-style), composite free fall (sim_composite unslowed bond),
   gravimeter phase (sim_edge4 item 8), light bending/Shapiro/perihelion regressions, frequency-domain sigma tables
   (sim_floor style) - all re-run with both gadgets on. Pass: same thresholds as before; report shifts (e.g. +0.564 m
   free-fall shift noted with the x gadget).
D Time-dependent mesh: a cell (row/column) inserted on the gapped 2D mesh under a packet, sudden vs ramped over T ticks.
   Does insertion re-excite the gapped doubler valleys? Measure doubler share and heat vs T; compare with the ungapped
   M4b numbers and the Earth-heating arithmetic (h < 1.6e-31 per nucleon per half-year swing).

## E: Dec 15 queue part 2 - 3D
E1 3D version of the free walk with both gadgets (three directions): cone isotropy, doubler gaps, light speed.
E2 3D quantum checks with stay-amplitude sleep and reflecting stopped cells: norm, interference, no signalling, Bell,
   bunching (reuse sim_quantum engine ideas; small grids).
E3 If time: 3D ten-species flow for a rotating ring (frame dragging sign and 1/r^3 falloff) and an orbiting pair's
   radiation pattern (plus/cross, quadrupole). Scope down if compute is too large; state what was not done.

## Output
Per test: results/*.txt + json, plots, and a short report. Then I update the spec, interesting_findings.md, and write
"where we landed" and a paper + runnable repo bundle (/home/claude/repo_bundle/) with run_all scripts.

## Version 2 after Fable critique (overrides above; critique scratch in /home/claude/sim_dec20_critique/)
Test B
- Add R0 = the model's own rule 22 (REVIEW.md): gravity reads only the record of regime-G random burns (KTM/Tilloy-Diosi
  class); predicts NO gravity-mediated entanglement. Also note Oppenheim-type stochastic classical gravity as the same family.
  Add a column "earlier rules replaced" to the B table: adopting R2 would replace rule 22 and reverse that headline.
- Split R1 into R1a (mean conditioned on posted board entries) and R1b (never conditioned). Split R5 into R5a (field
  jumps on any posting) and R5b (jump propagates from the posting at c).
- One 1D kernel for all rules, U0 <= 0.01, field enters the coin angle only (cells match across branches), one joint
  state table. Rules differ only in the map to U: R2 controlled on place; R3 = R2 + state-independent dephasing in a
  stated basis at rate lambda; R4 hidden place drawn at the split; R6 = R2 + merge below epsilon (state what the merged
  value is: mean = R1, sampled branch + board entry = R3).
- Observables, since a static two-place source gives Bob 0.5(P_L+P_R) for R2/R3/R4 by construction:
  (a) source recombined at angle theta; Bob records probe and port jointly (R4 must signal: >= 0.207 TV);
  (b) source visibility vs the probe's which-path knowledge; (c) two-source entanglement (negativity, BMV/QGEM toy);
  (d) momentum of source + probe (conservation / kicks). Plus Joshua's symmetric split (test mass at centre).
- Pre-register: R1 TV ~ U^2, R5a ~ U, R4 >= 0.2, R2/R0/R3 at numerical floor for signalling.
- B3 becomes arithmetic: which-path graviton number ~ (m/m_P)^2 (d omega / c)^4; R2 does not make lab objects classical;
  in 1D difference pulses never decay, so versions never re-merge except via R6.
- B4: scan Diosi-Penrose in (kappa, R0): Donadi R0 > 5.4e-11 m; sodium-cluster record (~170 kDa, Nature 2026) gives
  E_G/hbar ~ 1.5e-11 /s (only kappa > 1.5e-13 excluded); QGEM mass 1e-14 kg, E_G/hbar ~ 76 /s -> kappa < 190 kills GIE.
  Bortolotti et al. NJP 28 064511 (2026) excluded generalised Karolyhazy. Say whether resolution kicks (heating).
- B5 Page-Geilker: one sanity row (excludes only R1b).
- R6 with epsilon in U units: QGEM surface field difference 7.4e-36; clocks need eps < 7.6e-21; one nucleon at Earth
  radius contributes 2.0e-61 (202 bits): merge-by-rounding without carry breaks linearity.
Test A
- Drop A1 (strawman: walk has no delay counter) and A4, and the static mass-precision bounds (unobservable).
- State where the accumulator lives (coin angle per packet). Register: rounded rule = cliff while step > packet then an
  envelope (eta 1.4e-4 at b = 14 -> 5.9e-8 at b = 28); carry rule loses overlap ~0.16 eps^2 T into |k| > pi/4 where f
  varies. Give bits vs tick length: clock redshift (Sr 1.45e-28 x JILA mm) b > 159 at Planck tick (134 at 8e-28 m cell),
  MICROSCOPE staircase b > 124, carry-loss extrapolations (b > 74 for 70 s coherence, > 149 for Earth heating).
C/D/E
- C1: register the x/y gadget shift against theta and eta(Ti,Pt) against tick length (estimate 9e-24 Planck tick,
  4.6e-16 at 8e-28 m cell); thresholds that already failed with the x gadget (3 of 10 in sim_wilson/results/reg1d.txt)
  are re-registered as shifts, not passes.
- D: move one column start (local), closed cycle to separate reversible work from irreversible doubler share. Run before
  any mesh-based R2.
- E: cut E2/E3. Only a k-space census of a four-component 3D walk (the two-component walk has no rest gap in 3D:
  zero energy at kz = -3 theta): doubler corners, gaps, cone isotropy, and what gadget would be needed.
