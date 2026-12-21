"""Pre-registered expectations and pass/fail limits for the Dec 14 round (plan I, version 2; order 2, 1, 3, 5, 4).

Written 2026-12-14 BEFORE any script in this folder produced output (results/thresholds_written.txt).
Do not tune these to results.  Anything decided after seeing output is marked POST-HOC where it is used.
"Plan" = the value registered in plans/round_dec14_plan.md; "mine" = derived by hand here before running.

Units: G, c, hbar SI unless a test says "cells and ticks".
"""
import math

# ====================================================================================== TEST 2: blocking
# World: the stored two-time-bin Bell pair (sim_edge4/item5/run_shared.py): Alice's photon is in bins at (12,6) [late,
# Bob H] and (11,6) [early, Bob V], moving West; cell (9,6) is stopped for some ticks.  Stops are scheduled windows
# (world.frozen); the board engine has no T field, so T flow is exempt from blocking by construction.
# Variants (blocking_engine.py):
#   'config'   refusal decided inside each configuration (branch) of the table
#   'amp'      refusal keyed on the cell: it refuses if in ANY configuration of the current table it holds a refused packet
#   'queue'    stored QueueEngine (arrivals enter the stopped cell and are stamped)
#   'merge'    stored round-2 rule (arrivals enter and share a label)
#   'reflect'  extra, not in the plan: a packet whose receiver is stopped turns round in its own cell
# Refusal (config, amp): least fixed point: a hop is refused if the receiver is stopped, or holds a refused packet.
T2_PATTERNS = {'no stop': None,
               'stop t=2 (early bin already inside)': [({(9, 6)}, 2, 3)],
               'stop t=1 (early bin still outside)': [({(9, 6)}, 1, 2)],
               'stop t=1..6': [({(9, 6)}, 1, 7)]}
T2_NOSIG = 1e-9                 # no-signalling: largest shift of any marginal
T2_ABLATION_FAIL = 0.05         # a failing rule must shift a marginal by at least this
T2_EXACT = 1e-9
# Bob's P(+) at 45 deg, by variant and pattern (plan: per-configuration blocking moves Bob 0.5 -> 1.0; mine: only when
# the early bin is still outside the stopped cell, because a bin already inside does not vacate a cell behind it)
T2_BOB45 = {
    'config': {'no stop': 0.5, 'stop t=2 (early bin already inside)': 0.5, 'stop t=1 (early bin still outside)': 1.0, 'stop t=1..6': 1.0},
    'merge': {'no stop': 0.5, 'stop t=2 (early bin already inside)': 1.0, 'stop t=1 (early bin still outside)': 0.5, 'stop t=1..6': 1.0},
    'amp': {k: 0.5 for k in T2_PATTERNS}, 'queue': {k: 0.5 for k in T2_PATTERNS}, 'reflect': {k: 0.5 for k in T2_PATTERNS},
}
T2_BOB_22 = 0.5 + 0.25*math.sqrt(2)     # 0.853553: P(+) at 22.5 deg when the bins have merged
# Alice-side statistic: distribution of the cell of Alice's photon at the end of a short run, summed over Bob's
# outcomes, compared between Bob's settings 0 deg (H/V) and 45 deg.  Stop t = 1..8, Bob's analyser at x = 14 (his
# detectors fire at tick 3).  Run length 14 ticks (holds) or 5 ticks (reflect: before the returning photon reaches Bob's optics).
T2_ALICE_TV = {'config': 0.0, 'amp': 0.5, 'queue': 0.0, 'reflect': 0.0}     # plan: amplitude-keyed shifts Alice by 0.5
T2_ALICE_X = {'config': ({5: 1.0}, {5: 1.0}), 'amp': ({5: 1.0}, {5: 0.5, 6: 0.5}), 'queue': ({5: 0.5, 6: 0.5}, {5: 0.5, 6: 0.5}),
              'reflect': ({12: 0.5, 13: 0.5}, {12: 0.5, 13: 0.5})}             # (Bob at 0 deg, Bob at 45 deg), mine
# one photon in two time bins, stop t=1..6: norm^2 of the table before renormalising (in phase, antiphase)
T2_NORM = {'config': (2.0, 0.0), 'amp': (1.0, 1.0), 'queue': (1.0, 1.0), 'reflect': (1.0, 1.0)}
T2_NORM_TOL = 1e-12
# Overall, plan: only the queue passes among {config, amp, queue}.  Mine: reflect also passes these three checks.
T2_PASSES = {'config': False, 'amp': False, 'queue': True, 'reflect': True, 'merge': False}
# Two-photon splitter row (bosonic occupation numbers, sim_quantum hom_world geometry).  "Takes them one at a time"
# = one intake per cell per tick; the second arrival waits one tick.  Coincidence P(one photon in each detector):
T2_HOM_REF = {0.5: 0.0, 0.6: 0.04, 0.8: 0.36}            # stored: sim_edge4/results/item9.txt T9.1
T2_HOM_ONE_INTAKE = {0.5: 0.5, 0.6: 0.52, 0.8: 0.68}      # mine: T^2 + R^2 (the photons no longer meet)
T2_HOM_NO_INTAKE_LIMIT_DIFF = 1e-12                       # blocking without the intake limit and no stop: unchanged
T2_ORDER_INTEGRATED_DIFF = 1e-12                          # which neighbour is served first: time-integrated counts equal
T2_ORDER_FIRST_CLICK = {'E first': 0.8, 'N first': 0.2}   # T = 0.8: P(first click at DE); order shows in arrival times
# Deadlocks and jams, classical packets (jam_automaton.py), 60 ticks:
#   strict = literal reading: one packet per cell, a cell holding a packet whose hop was refused accepts nothing,
#            cells handled one at a time in a fixed oververse order
#   lenient = refused only if a chain of refusals leads to a stopped cell (simultaneous hand-over allowed)
T2_DEADLOCK = dict(
    free_headon_strict=True,             # two packets head-on in open space: stuck for good
    free_headon_lenient=False,
    released_headon_strict_west_first=False,   # no capacity cap, "refuses while waiting": order West-first clears
    released_headon_strict_east_first=True,    # ... order East-first deadlocks -> the order matters
    shell_strict=True,                   # four packets converging on a stopped cell: head-on through the centre after release
    shell_lenient=False)
T2_JAM_DENSITY = 1.0                     # packets per cell in the queue behind a stop (both readings), 6 packets -> 6 cells

# ====================================================================================== TEST 1: insertion blips
T1_H0_KM_S_MPC = 67.4                    # as sim_c1 (looked up there)
# (a) 1D chain, level T0 = 1, exact one-hop wave rule, real insertion of a cell
T1_MONOPOLE_SPLIT = -1.0                 # sum over cells of (level - T0) after a T-split insertion, any share (plan: "monopole deficit?" -> mine: yes, exactly one cell-fill)
T1_MONOPOLE_COPY = 0.0                   # stored newborn-copy rule (rule 27): no dip at all in a uniform level
T1_MONOPOLE_BREATHING = 0.0              # newborn copies T0 and takes sigma/2 from each neighbour: second moment only
T1_MOMENT_TOL = 1e-12
T1_SPLIT_PERSISTS = 1e-9                 # after 2000 ticks the summed deficit is still -T0 (the wave rule relocates the dip, it does not heal it)
T1_INFLOW = (1.0, 1e-9)                  # net T that flows in through a surface 100 cells away, in units of T0
# (b) spectra of the record on a 48^3 lattice, 20000 random blips: log-slope of the power against k at small k
T1_SLOPE_MONO = (0.0, 0.15)
T1_SLOPE_BREATH = (4.0, 0.25)
# (c) random against scheduled insertion: Fano factor (variance / mean) of the number of insertions in a block of 1024
#     neighbouring cells during a tenth of the insertion period
T1_FANO_RANDOM = (1.0, 0.1)
T1_FANO_SCHEDULED_MAX = 0.02             # clock rule D phases (phase/2, (phase+1)/2): no floor at long wavelengths
# (d) SI mapping.  A blip of deficit Q [kg s: mass-equivalent x duration], rate 3 H0 per cell, cell size l:
#     record noise S = Q^2 3H0 / l^3, and regime G has S = m0^2 / (4 (4 pi)^1.5 R0^3 lambda), so
#     monopole:  R0^3 lambda = m0^2 l^3 / (4 (4 pi)^1.5 Q^2 3 H0)                       slope -3 (plan)
#     breathing (second moment Q l^2, record noise S R0^4 at k ~ 1/R0, as sim_c1):  lambda proportional to R0^+1 (plan)
T1_SLOPES = dict(monopole=-3.0, breathing=+1.0)
T1_NATURAL_Q = 'Planck mass x Planck time (one Planck-energy fill held for one tick): an ASSUMPTION, nothing fixes Q'
T1_NATURAL_R03LAM = (7.3e-42, 0.2)       # mine: R0^3 lambda for that Q and Planck cells (relative tolerance); LPF edge is 1.606e-44
T1_NATURAL_INSIDE_WINDOW_AT_1E7 = True   # lambda = 7.3e-21 /s at R0 = 1e-7 m, window 1.8e-23 .. 1.3e-16
T1_C1_MONOPOLE_MIN_U_OVER_CRIT = 7e16    # plan: monopole blips are sim_c1 source (i): >= 7e16 critical anywhere in the window
T1_C1_LIMIT = 1e-6                       # sim_c1 TOTAL_ENERGY_MAX_OVER_CRIT
T1_BREATHING_Q_BEST_CORNER = (590.0, 0.1)  # plan "~600 kg" (unit is kg s) at R0 = 4.2e-5 m, lambda = 1.8e-14 /s, Planck cells
T1_BREATHING_SHORTFALL_DECADES = (53.7, 0.3)   # mine: log10(needed Q / natural Q)
# (e) information and back-action: draws with probability p_n = b + s n (n = occupancy of the branch)
T1_INFO_BLIND = 1e-15                    # s = 0: mutual information and dephasing per draw both exactly 0
# (f) evenness: relative scatter of the cell count of a patch that started as N0 cells, random insertion, growth 1024
T1_YULE_TOL = 0.1                        # measured / sqrt((1 - 1/G) / N0) within 10%
T1_AS = 2.1e-9                           # primordial scalar amplitude (recalled, Planck 2018 VI, arXiv:1807.06209)

# ====================================================================================== TEST 3: true zero
# family f = exp(-U) [1 - (U/U*)^p],  U = GM/(c^2 r) in the isotropic-type radius of sim_edge2 item C
T3_BETA_TOL = 1e-12                      # p >= 3 keeps beta = 1 (series coefficient of U^2 equals 1/2); p = 2 does not
T3_SHADOW = {(4.0, 3): (0.050, 0.004), (2.0, 3): (0.085, 0.015)}     # mine, hand estimate: shadow against Schwarzschild
T3_SHADOW_U1_EXCLUDED = True             # mine: U* = 1, p = 3 gives a shadow above the EHT VLTI 2-sigma upper edge (+10%)
T3_EXP = dict(shadow=0.0463, isco=-0.0692)   # stored exponential reading (sim_edge2/results/itemC.txt)
# echo delay off a mirror at r* = 1/U* in the unmodified exponential metric: 2 Int_{r*}^{2} exp(2/r) dr  [GM/c^3]
T3_ECHO = {1.0: 8.3, 2.0: 27.0, 4.0: 274.0}      # plan
T3_ECHO_TOL = 0.02
# smooth family: the hop rate f^2 vanishes as (r - r*)^2, so the coordinate time to reach r* + eps grows as 1/eps
T3_SMOOTH_DIVERGENCE_EXPONENT = (-1.0, 0.05)
T3_SMOOTH_DELAY_60MSUN_MIN_S = 1e30      # mine: lattice-regularised (Planck cells) round trip for 60 Msun, eikonal
# rule A (staggered coin, sim_c2) in 1D through a linear ramp f = kappa (x* - x) down to stopped cells:
#   dispersion sin(omega) = f^2 sin(k): the packet turns back where f^2 = sin(k0), BEFORE the stopped cells (mine)
#   round trip from the top of the ramp:  2 cos(k0)/kappa x Int_{sqrt(s)}^{1} dphi / sqrt(phi^4 - s^2),  s = sin k0
T3_RAMP = dict(kappa=1/200.0, k0s=(0.1, 0.05, 0.025))
T3_RAMP_RETURNED_MIN = 0.99
T3_RAMP_DELAY_TOL = 0.03
T3_RAMP_NORM_TOL = 1e-9
T3_QNM_SHIFT_MAX_U4 = 0.01               # l = 2 mode of operator A at U* = 4, p = 3 within 1% of the stored 0.46422 - 0.09212i
T3_WALL_ECHO_U = 2.0                     # time-domain run with a mirror at r* = 1/2: first echo 27 GM/c^3 after the prompt burst
T3_WALL_ECHO_TOL = 0.15

# ====================================================================================== TEST 5: parity slip
# rule A needs coin signs + - + -.  One inserted cell leaves two equal neighbours (a parity slip).
T5_SLIP_R = '1 - f^4'                    # plan: share turned back by one slip in uniform f, 1D
T5_SLIP_TOL = 0.10                       # measured / (1 - f^4) within 10% at k0 = 0.025 for f = 0.999, 0.99, 0.9
T5_SLIP_K_INDEPENDENT = 0.15             # mine: ratio at k0 = 0.1 over ratio at k0 = 0.025 within 15% of 1 (does not fall with wavelength)
T5_2D_WALL_TOL = 0.15                    # 2D checkerboard, straight wall of slips, normal incidence: share turned back / (1 - f^4)
T5_MANY_SLIPS = dict(f=0.99, n=40)       # 40 random slips: transmitted share within x3 of (f^4)^40 = 0.200 (mine, incoherent estimate)
T5_DOUBLED_SPEED = ('2 f^4 - 1', 0.005)  # mine (a guess): every cell doubled, child copies its parent's sign (+ + - -): speed cos(2 chi)
T5_PAIR_INSERT_R_MAX = 1e-6              # rescue: cells inserted in pairs (+ - kept): nothing turned back

# ====================================================================================== TEST 4: stopped-core pull
# spherical wave layer (level + radial current, no damping), uniform ball of held packets, radius a, bill sigma per
# volume; threshold sigma_th = 2 c^2 T0 / a^2 (level reaches zero at the centre).  load = sigma / sigma_th.
T4_LOADS = (0.5, 1.0, 2.0, 4.0, 8.0)
T4_DEBT_RATIO = (1.0, 0.01)              # debt rule (billed funded or not, level may go negative): far flux / bill
T4_PAYG_FORMULA = '1 - (1 - 1/load)^1.5 for load > 1, else 1'     # mine: true stop, T spent only by cells that tick
T4_PAYG_TOL = 0.10                       # relative, on the time-averaged far flux
T4_PAYG_SATURATION = '4 pi c^2 T0 a'     # pull of an overloaded stopped core: set by its radius, not its content
# observation used: GW150914 masses 36 + 29 -> 62 solar (recalled; Abbott et al., PRL 116, 061102 (2016))
