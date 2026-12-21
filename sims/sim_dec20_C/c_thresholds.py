"""PRE-REGISTRATION for items C1 and D of ../plans/round_dec20_plan.md ("Version 2 after Fable critique" overrides).
Written BEFORE any script of this folder was run (time stamp: results/thresholds_written.txt).
Seen beforehand: the plan, interesting_findings.md items 5-10, sim_wilson/results/reg1d.txt, w1.txt, td.txt, sim_wilson_y/results/wy1.txt,
sim_tenflow/results/m1.txt, m4.txt, sim_outflow/results/k1.txt, k4.txt, sim_composite/results/l1.txt, sim_edge4/results/item8.txt,
sim_dec20_critique/arith.py, e1_check.py.  No new number was computed before this file.
'plan' = stated in the plan / critique / an earlier stored log;  'mine' = my own expectation with its reason.
The three thresholds that failed with the x gadget alone (reg1d.txt: W7a free fall, W7b composite R unchanged, W7c gravimeter 1 %)
are registered here as SHIFTS with a predicted size, not as passes (plan V2).

Tick with both gadgets (sim_wilson_y placement B): Sy C Sy C G2y Sx C Sx C G2x, C = exp(-i th sz), th = th0 f(x), rho_x = rho_y = RHO.
Units: cells and ticks; light moves 2 cells per tick (c = 2); rest energy E0 = 4 th.
"""
import math
RHO = 0.3

# =============================================================================================== C1-B  band (c1_band.py)
B_THETAS = (0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125, 1e-3, 1e-4)
B_ID_TOL = 1e-12        # mine (identities): (1) on the line k_y = 0 the tick with both gadgets IS the x-gadget tick, G2y(0) = 1, so every 1D-x
#                         regression of reg1d.txt (W7a-d) carries over unchanged; (2) E(0, k) = E(k, 0) (placement B is x <-> y symmetric up to a
#                         cyclic shift of the factors); (3) E(0) = 4 th.
B_SHIFT = (0.564, 0.006)   # plan (reg1d.txt, three masses): free-fall factor F = dlnE0/dlnf x E0 E''(0) / c^2;  [F(RHO) - F(0)] / th = +0.564
#                            at every th in B_THETAS, along x.
B_ISO = 1e-5            # mine (finding 10: cone equal in 8 directions to 2e-7): F along 8 directions (0, 22.5, ..., 157.5 deg) equal to this, every th
# mine: the shift is a Wilson term (a mass that grows as k^2), E^2 = (4 th + a k^2)^2 + 4 k^2 with a ~ 0.28 (0.564 = 2 a), so
B_LIMIT = (0.557, 0.2)  #  the speed shift is NOT a small-k effect: D = [E^2(k, th) - E^2(k, 0) - (4 th)^2] / (4 k^2 th) = 0.557 within 20 % at
#                          th = 0.003125 and k = 0.03, 0.1 (k >> th): a massive walker's limiting speed exceeds the light speed by 0.28 th.
B_LIGHT_ALPHA = (0.015, 0.06)   # mine: light on axis becomes dispersive, v_group / 2 - 1 = alpha k^2 with alpha = 3 a^2 / 8 = 0.029 (factor 2 window);
#                                 without gadgets light on axis has alpha = 0 exactly.
# plan V2 arithmetic: eta(Ti, Pt) = 0.564 th_N x 8.6e-4 (th_N = nucleon coin angle; 8.6e-4 = the critique's composition number, an estimate):
B_ETA_PLANCK, B_ETA_CELL, B_ETA_TOL = 9e-24, 4.6e-16, 0.1       # at the Planck tick and at the cell bound 8e-28 m; reproduced within 10 %
MICROSCOPE = 2.7e-15

# =============================================================================================== C1-W  time domain on a regular torus (c1_walk.py, walk2d.c)
W_CODE = 1e-12          # C kernel against the Bloch tick (one tick of a plane-wave mixture) and norm error
W_FALL = dict(N=512, sig=32.0, g=2e-5, T=600, thetas=(0.1, 0.05), dirs=((1, 0), (0, 1), (1, 1), (2, 1)))
W_FALL_EIK = 3e-3       # mine (K1 registered 1e-3 with sigma 200, T 4000): fall of the centroid (quadratic fit) against the tick's own band rays,
#                         bundled over the packet's momenta: |ratio - 1| <= 3e-3 in every run (2 th x 4 directions x 2 rho)
W_FALL_SHIFT = 0.05     # plan-as-shift: (a_both / a_none - 1) of the wave = that of the band rays within 5 % (relative), every th and direction
W_FALL_ISO = 3e-3       # mine: with both gadgets the wave's a / (g c^2) is the same in the 4 directions to this
W_GRAV = dict(N=512, sig=32.0, g=2e-5, T=300, th=0.05, sep=200, dirs=((1, 0), (1, 1)))
W_GRAV_EIK = 1e-3       # plan (sim_edge4 8.1 'needed <= 1e-3'): relative phase of two rest packets against first-order band theory
#                         -T (f1 - f2) <th dE/dth>_packet, both rho, both directions
W_GRAV_SHIFT = 1e-4     # mine: phase(both) / phase(none) - 1 = the same ratio of <th dE/dth>_packet to this (absolute); reg1d saw +2.07e-5 along x
W_GRAV_NAIVE = (0.97, 1.0)   # plan-as-shift (reg1d: 0.9854 at both rho, the '1 %' failure): phase / [-E0 (f1 - f2) T] lies in this window and is the
#                              SAME for both rho to 1e-3: the deficit is the packet's own momentum spread (time dilation), not the gadget
W_MESH1D = dict(U0=0.004, w=30.0, X=4000, th=0.025, k=0.025, sig=150.0, T=1550, xa=1300.0)
W_LIGHT_SPEED = 1e-5    # mine: light packet (th = 0, sigma 60 cells, k0 = 0) on the 1D graded mesh with the gadget: centroid advance / (2 T) - 1
W_SHAPIRO = (2.0042, 0.01)   # plan (m1.txt): Shapiro delay / integral of U from the cell count, unchanged by the gadget (geometry), within 1 %
W_LAG = 0.03            # plan (m1: 3 %): massive packet's lag behind the flat mesh against the ray of the tick's OWN band, both rho
W_LAG_SHIFT_SIGN = +1   # mine: lag(both) / lag(none) - 1 is positive?  NOT registered (no derivation); reported only.

# =============================================================================================== C1-P  composite (c1_pair.py; 1D, relative-coordinate ring)
P_POINTS = ((0.05, 0.6), (0.05, 0.9), (0.05, 1.2), (0.025, 0.6), (0.025, 0.9))     # (th, contact phase Phi); unslowed bond, opposite movers
P_CODE = (0.99885, 2e-4)     # stored reg1d.txt: R = a_pair / a_free at (0.05, 0.6) with the gadget
P_R = 0.02                   # plan (reg1d: |R - 1| <= 0.02; sim_composite coin world 0.004-0.014): |R - 1| at every point
P_KAPPA = (0.8, 1.1)         # mine: the pair's speed shift follows its constituents' coin angle, not the pair's energy:
#                              kappa = (E E_KK / 4 - 1)_pair / (E0 E'' / 4 - 1)_free in this window (it would be ~2 if it followed the pair's energy)

# =============================================================================================== C1-R  rays (c1_rays.py), H = sqrt(m^2 f^2 + f^4 k^2 (1 + eps f))
R_EPS = (0.0, 0.015, 0.03)   # eps = 0.557 th for a massive body; light has eps = 0
R_BEND = (4.0013, 1e-3)      # plan (m1.txt): light bending x b / GM, unchanged (identity: light has no Wilson shift at k -> 0)
R_PERI0 = (1.0008, 5e-4)     # plan (m1.txt): perihelion advance / (6 pi GM / p) at eps = 0
R_PERI_SLOPE = (1.0/3.0, 0.15)   # mine (first-order perturbation theory: weight m, inertia m / (1 + eps), kinetic coupling f^3 (1 + eps f); a = b = 1 - eps,
#                                  d = 3 - 2 eps in units of GM (1 + eps)): advance ratio = 1.0008 + eps / 3; slope within +-0.15

# =============================================================================================== C1-S  one seam, time-domain packets (c1_sigma.py; copy of sim_wilson_y)
S_POINTS = ((0.0, 0.115), (0.05, 0.115), (0.1, 0.115), (0.05, 0.23), (0.1, 0.23))   # (th, q0), rule S-cos-12; S-cos-16 at (0.05, 0.115)
S_CODE = {('S-cos-12', 0.3): 1.86849e-04, ('S-cos-12', 0.0): 1.85879e-04, ('S-cos-16', 0.3): 1.81799e-04, ('S-cos-16', 0.0): 1.80847e-04}   # stored wy1.txt 'left'
S_CODE_TOL = 1e-5            # relative: the copied stepper reproduces the stored runs
S_RATIO = 0.10               # mine: |left(both) / left(none) - 1| <= 0.10 at every point (the x gadget alone raised sigma_G by 89-121 % at th = 0.1,
#                              w1.txt; I attribute that to its anisotropy, which the y gadget removes)
S_OUTSIDE = 1e-10            # plan (wy1 Y4): with both gadgets nothing outside the G box above this (absolute), every point
S_NORM = 1e-12

# =============================================================================================== D  moving one column start (d_move.py)
# Mesh: NY rows of rings; rows below the start have NB columns, rows from the start up have NB + 1; splice S-cos-12 at the start.
# A = start at row NY/2;  B = start one row lower (one cell inserted into row NY/2 - 1: the column got one cell longer).  Local change.
# Ramp rule (mine, defined here): each mesh-dependent factor O of the tick (x shifts, lazy shifts, y shift with its splice, the two bond
# involutions) is interpolated as O(s) = O_A (O_A^+ O_B)^s (principal branch, eigenvalue -1 -> exp(+i pi s)); s(t) = sin^2(pi t / 2T), t = 1..T
# (the schedule of M4b).  T = 1 is the sudden change with the new cell empty.  O_A^+ O_B is the identity outside the splice block.
# State: the uniform rest state of mesh A (p1 = 1 on every cell, new cell empty) = a packet at rest of infinite width.
# Readings on the final (static) mesh by quasi-energy windows from the autocorrelation <psi|U^t|psi>: 'high' = |E| > 0.55 (doubler scale: the
# smallest doubler energy with both gadgets is 0.62), 'neg' = -0.55 < E < 0, h = <|E|> - 4 th; all per density (x number of cells).
D = dict(NY=64, NB=64, rule='S-cos-12', th=0.05, ramps=(1, 4, 16, 64, 256, 1024), E_cut=0.55, M=512)
D_CODE = 1e-11               # U(s = 0) = U_A, U(s = 1) = U_B, unitarity at s = 0.3 and 0.7, rest states stationary, window weights sum to 1
D_SUDDEN_TOTAL = 1e-9        # identity: sudden, total excitation x cells = cells / (cells + 1)
D_SUDDEN_H = (0.1, 3.0)      # plan (M4b registered window; 1D ungapped measured 1.47): h, sudden, both gadgets
D_SUDDEN_HIGH = 0.5          # mine: sudden insertion DOES re-excite the gapped doublers: high share / density >= 0.5 (a one-cell hole is mostly high k)
D_RAMP_HIGH_64 = 1e-3        # mine: high / density at T = 64 (estimate 3e-5 from a second-derivative jump of the schedule across a gap 0.6)
D_RAMP_SLOPE = -3.5          # mine: log-slope of high / density between T = 64 and 1024 at most this (M4b: negative-band share fell as T^-4.5)
D_NEG_64 = 1e-3              # mine: neg / density at T = 64, th = 0.05 (M4b at m = 0.1: 4.7e-6)
D_GAP_HELPS = 0.1            # mine: at T = 64 the share at |k_x| >= pi/4 (row FFT, x-doublers) with both gadgets <= 0.1 x the ungapped mesh's
D_H_T = 3.0                  # mine: h >= -1e-9 always (the rest state is the lowest state) and h x T <= 3 for T >= 64 (in-band work ~ 1 / T; M4b 0.07-0.27)
D_CYCLE_LEFT = 1e-6          # mine: closed cycle (A -> B over T, B -> A over T): probability left in the removed cell / density at T >= 64
D_CYCLE_HIGH = (0.5, 4.0)    # mine: high share after the cycle / after one move, T = 16 and 64 (two ramps: 2x if incoherent)
D_THETA_HIGH = 3.0           # mine: high / density at T = 64 changes by less than this factor between th = 0.1 and 0.025 (the gap does not scale with th)
D_THETA_NEG = 3.0            # mine: neg / density depends on th x T: (th 0.1, T 64) against (th 0.05, T 128) within this factor
D_SIZE = 0.10                # mine: 64 x 64 against 96 x 96 at T = 64: high and neg per density agree within 10 %
# Earth-heating arithmetic (plan; numbers of m4.txt): heat per nucleon per half-year = 2 dU h E_Planck, allowed 2.1e-31 J -> h < 1.6e-31;
# one insertion per cell every ~4e59 ticks.  Reported: the T needed by the measured laws against 4e59.
EARTH_H_MAX, EARTH_TICKS_PER_INSERTION = 1.6e-31, 4e59
M4B = dict(sudden_h=1.4685, sudden_neg=0.4992, neg={64: 4.7e-6, 256: 1.3e-8, 1024: 2.0e-11}, h={64: -1.122e-3, 256: -1.073e-3, 1024: -2.001e-4})   # stored m4.txt (1D, ungapped, m = 0.1)

if __name__ == '__main__':
    import hashlib, os, time
    here = os.path.dirname(os.path.abspath(__file__))
    stamp = os.path.join(here, 'results', 'thresholds_written.txt')
    if not os.path.exists(stamp):
        md5 = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
        open(stamp, 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '  md5 of c_thresholds.py as registered: ' + md5 + '\n')
    print(open(stamp).read().strip())

# =============================================================================================== AMENDMENT 1 (design only; written BEFORE any run of
# c1_walk.py, time in results/amendment1_written.txt).  Writing the kernel I estimated the spreading of the registered packets: sigma 32 at
# th = 0.05 grows to ~190 cells in 600 ticks on a ring of 512 (it wraps and meets the seam of the linear field).  Geometry changed, windows unchanged:
W_FALL = dict(N=768, sig=48.0, g=2e-5, T=320, thetas=(0.1, 0.05), dirs=((1, 0), (0, 1), (1, 1), (2, 1)))
W_GRAV = dict(N=768, sig=48.0, g=2e-5, T=200, th=0.05, sep=200, dirs=((1, 0), (1, 1)))
