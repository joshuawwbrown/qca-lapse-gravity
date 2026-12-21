"""Pre-registered expectations and pass/fail limits for the state-machine round (plans/statemachine_plan.md,
"Version 2 after Fable critique"; run order 4, 2, 5, 1, 3).

Written 2026-12-15 BEFORE any script in this folder produced output (results/thresholds_written.txt holds the time).
Do not tune these to results.  Anything decided after seeing output is marked POST-HOC where it is used.
"plan" = value registered in the plan; "mine" = derived by hand here before running; "stored" = from an earlier log.
Units: cells and ticks (c = 1) unless SI is stated.
"""
import math

# ============================================================================ TEST 4: quantum checks (sm_engine.py)
# World (the stored two-time-bin pair, 1D): the "bin" packet moves West in two time bins (cells 11 = early, 12 = late)
# and is entangled with the polarisation of the "pol" packet: (|early>|H> + |late>|V>)/sqrt 2.  Cell 9 is the special
# cell (sleep cell, or demand cell).  Timer variants for a sleep cell with timer n = 3:
#   'label'  the timer is part of each copy's label (stored rule 15, the queue)
#   'occ'    cell state A/B is one flag per cell, set if ANY configuration of the conditioned table holds a packet
#            that does not leave this tick; a state-B cell refuses arrivals (they wait)        [design as written]
#   'whole'  one whole-tick timer register per cell; an arrival is an interrupt that restarts it; everything in the
#            cell leaves when it expires                                                       [design as written]
#   'stay'   no timer: rule A staggered coin, direction kept with amplitude cos th, reversed with i sin th   [rescue]
T4_NOSIG = 1e-9                  # no-signalling: largest shift of any marginal
T4_FAIL_MIN = 0.05               # a rule that "fails" must shift a marginal by at least this
T4_EXACT = 1e-9
T4_SLEEP_N = 3
# statistic B: P(+) of the pol packet at 0, 22.5, 45 deg, sleep cell absent vs present on the far side
T4_POLSIDE_SHIFT = {'label': 0.0, 'occ': 0.0, 'whole': 0.5, 'stay': 0.0}            # plan: label < 1e-9; mine: whole 0.5 (bins merge)
T4_WHOLE_P45, T4_WHOLE_P22 = 1.0, 0.5 + 0.25*math.sqrt(2)
# statistic A: total-variation shift of the bin packet's final cell between pol-side settings 0 deg and 45 deg
T4_BINSIDE_SHIFT = {'label': 0.0, 'occ': 0.5, 'stay': 0.0}                          # plan: occupancy-keyed 0.5; 'whole' not registered (norm fails first)
# norm^2 of one packet in two bins (in phase, antiphase) after the sleep cell, before renormalising
T4_NORM = {'label': (1.0, 1.0), 'occ': (1.0, 1.0), 'whole': (2.0, 0.0), 'stay': (1.0, 1.0)}   # stored: merged timers break the norm (7.36 in the long run)
T4_PASSES = {'label': True, 'occ': False, 'whole': False, 'stay': True}
# interference: birefringent sleep cell (timer n_H for H, n_V for V), then a 45-deg analyser with phase phi
T4_VIS_EQUAL_MIN = 1 - 1e-9      # label timers (3, 3)
T4_VIS_DIFF_MAX = 0.2            # plan: label timers, arm timers differ (3, 4): visibility < 0.2; mine: 0 exactly
# rescue, two arms as wave packets under the coin with th and th (1 - eps): visibility and phase
T4_WALK = dict(N=8192, sigma=60.0, k0=0.3, th=0.2, T=1500, eps=(1e-3, 1e-2))
T4_WALK_VIS_MIN = 0.99
T4_WALK_PHASE_TOL = 0.01         # |phase| / (|E(th) - E(th(1-eps))| T) - 1
T4_CHSH = 2*math.sqrt(2)         # label and stay, both packets through sleeping cells; tolerance T4_EXACT
# two identical photons on a 1D splitter of transmission T: coincidence
T4_HOM_FREE = {0.5: 0.0, 0.6: 0.04, 0.8: 0.36}                                      # (T - R)^2, stored item9
T4_HOM_ONE = {0.5: 0.5, 0.6: 0.52, 0.8: 0.68}                                       # occupancy-keyed acceptance: T^2 + R^2 (stored Dec 14)
# demand variants.  Chooser = pol side ("Alice": no measurement, 0 deg, 45 deg at tick 0); demand cell 9 is on the
# bin side ("Bob").  Statistic: total-variation shift of Bob's final (cell, direction) distribution.
#   'amp'      cost = the phase rotation itself, same in every branch, no record, no back-action     [plan: passes]
#   'expect'   cell draws the EXPECTED arrival (sum |a|^2 of the conditioned table); it stops for that tick if the
#              draw exceeds 0.75;  stop = 'wait' (arrival held one tick) or 'reflect' (Dec 14 mirror)
#   'record'   cell draws a random burn on what it holds (hit probability s = 0.5 per packet, amplitudes updated by
#              sqrt(s), sqrt(1 - s): stored rule 22); a hit stops the cell: it reflects the packet
#   'record_noupdate'  ablation: hit probability s x expected content, amplitudes not updated
T4_DEMAND_STOP_AT, T4_BURN_S = 0.75, 0.5
T4_DEMAND_SHIFT = {'amp': 0.0, 'expect_wait': 0.5, 'expect_reflect': 1.0, 'record': 0.0, 'record_noupdate': 0.25}
# plan: "expectation-sourced with a stop threshold: Bob shift up to 0.5" -> counts as confirmed if the shift >= T4_FAIL_MIN;
# mine for this world: 0.5 (wait: 0 deg delays every branch one tick), 1.0 (reflect), 0.25 (ablation: 2 x |0.25 - 0.125|).
T4_RECORD_P_REFLECT = 0.5
T4_MIRROR_MIN = 1 - 1e-12        # rule A cell with f = 0: share turned back (stored 1.000000000)

# ============================================================================ TEST 2: gravity from the flow layer
# Cubic lattice, level p per cell, current j per link, leapfrog, c^2 = 0.25, no friction; smooth lump sink (sigma 2).
T2_N, T2_C2, T2_STEPS = 128, 0.25, 180           # read before periodic images arrive (nearest image front reaches r = 24 at step 208)
T2_LEVEL_READ_MAX = 1e-6         # plan: level-read redshift < 1e-6 of GR: |T0 - level| / tally at r = 10, 16
T2_INFLOW_EXPONENT = (-2.0, 0.05)  # mine: the sensed inflow |j| falls as r^-2 (r = 10..24), so it is not a 1/r potential either
T2_TALLY_TOL = 0.005             # tally x 4 pi c^2 r / S = 1 at r = 10, 16, 24 (stored point sink: 0.08% at r = 8)
T2_CARRIED_MAX = 1e-10           # packet-carried integral minus cell tally, random walk under a pulsing sink (critique scratch: 0.0)
T2_REDSHIFT = (0.83527, 1e-4)    # plan: exp(-(U(5a) - U(50a))) from the radial flow run, packet-carried
T2_BEND = (4.00, 0.01)           # plan: deflection x b / a at b = 1000a (stored 1.0031 x 4)
T2_SHAPIRO = (2.00, 0.01)        # plan: one-way delay / [a ln(4 X^2 / b^2)] at b = 1000a, X = 1e6 a (stored 1.0006 x 2)
T2_PERIHELION = (1.0, 0.005)     # mine: advance / (6 pi a / p), r_p = 3000a, e = 0.3 (stored 1.0010), i.e. beta = 1
T2_CIRC_MAX = 1e-12              # sinks only: largest plaquette circulation / largest |j|
T2_FORCED_GROWTH = (2.0, 0.01)   # circulation pushed in on a ring: grows x2 from 50 to 100 steps where it is put ...
T2_FORCED_OUTSIDE = 1e-12        # ... and stays 0 outside (critique scratch)
T2_FRAME_DRAG_SCALAR = 0.0       # plan: scalar variant has no frame dragging; stored consequence alpha1 = -8, Mercury +993 arcsec/century
T2_GM_FIELD_TOL = 0.05           # ten species: curl of the momentum-fed species round a spinning ring / Biot-Savart sum = 1 (stored Lense-Thirring 1.0036)
T2_TENSOR_SCALAR_MAX = 1e-3      # plan: scalar variant plus + cross share of the far tidal field < 1e-3 (stored probes, r > 55)
T2_TENSOR_TEN_NONTT_MAX = 0.03   # ten species: share that is not plus/cross at r ~ 60 (stored 0.3 to 2.8%)

# ============================================================================ TEST 5: stopped core
# Spherical wave layer (as sim_dec14/t4_corepull.py).  Ball radius 20, bill sigma per volume, tally stop at U* = 1.6.
# load = sigma a^2 / (2 U*)  (static tally at the centre = load x U*).
T5_USTAR, T5_LOADS = 1.6, (0.5, 1.0, 2.0, 4.0, 8.0)
T5_HOLD_RATIO = (1.0, 0.01)      # plan: demand keeps running while stopped: pull / content = 1.000 within 1%
T5_DOONLY = {2.0: 0.6464, 4.0: 0.3505, 8.0: 0.1815}     # plan 0.65, 0.35, 0.18: no demand while stopped, 1 - (1 - 1/load)^1.5
T5_DOONLY_TOL = 0.10
T5_INFLOW_RATIO = (1.0, 0.01)    # mine: 'hold': T inflow through the core surface / bill = 1 ...
T5_DUTY_STOPPED_MAX = 0.02       # ... while the centre shell's tick duty is ~0 at loads >= 2 (so tick rate is NOT inflow rate)
T5_ECHO = (18.1, 0.01)           # plan: mirror at r* = 1/U* in the exponential reading, round trip from r = 2, GM/c^3 (quadrature and hop-by-hop)

# ============================================================================ TEST 1: kinematics
T1_M, T1_KS = 0.05, (0.02, 0.05, 0.15, 0.3)
T1_V_LATTICE_TOL = 0.005         # measured group velocity / lattice dispersion - 1
T1_V_SR_TOL = 0.01               # measured group velocity / [k / sqrt(k^2 + m^2)] - 1
T1_PHOTON_V_TOL = 1e-9           # m = 0: exactly one cell per tick
T1_BURN_TOL = 0.01               # phase per tick / (gamma m) - 1   (gamma from the measured speed)
T1_CLOCK_TOL = 0.01              # phase per tick at the packet centre / (m / gamma) - 1
T1_SPLIT_EXACT = 1e-12           # E = (E - k v) + k v is an identity: it cannot fail
T1_ADDITIVE_RATIO = (5.996e7, 0.01)   # plan 6e7: additive tick budget (clock gets 1 - v) / relativistic shift at 10 m/s = 2c/v
T1_WALK_LOWSPEED = (1.0, 0.01)   # walk: shift / (v^2/2) at 10 m/s (mine: tan(m)/m = 1.00083 at m = 0.05); smooth, no staircase

# ============================================================================ TEST 3: bounds (arithmetic to verify)
T3_TOL = 0.05
T3_D_JILA = 4.8e-31              # s; plan
T3_D_CS = 2.0e-54                # s; plan
T3_CELL = 8.0e-28                # m; plan (stored 7.96e-28)
T3_SUPPLY = 1.6                  # units per Planck tick if hops wait for T; plan
T3_BATTERY_RATE_TOL = 1e-6       # deterministic inflow: tick rate / inflow - 1 for every battery size (mine: size drops out)
T3_BATTERY_JITTER = 1.0          # deterministic inflow: largest timing error in ticks, every battery size
T3_BATTERY_NOISE_TOL = 0.15      # noisy inflow: variance of tick count per step / inflow variance per step, battery >= 10 units
