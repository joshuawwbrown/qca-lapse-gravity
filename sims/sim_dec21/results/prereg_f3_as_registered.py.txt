"""PRE-REGISTRATION, item F3 (what a new cell holds when it is inserted under moving matter).
Written after F1 and F2 had run and before any F3 code of this folder was run.  `python3 prereg_f3.py` writes the stamp.
Plan: round_dec21_plan.md V2, F3: the registered ramp of sim_dec20_C/d_ops.py already has an exact rest state when the spare slot
is FULL, and slower is WORSE for moving states (row phase q = 0.098: 1.3, 8.5, 21.6 cells of excitation at T = 16, 64, 256).  Test
what the new slot holds (empty, copied, isometric split as in review rule 26) for moving states against q and T; find a rule whose
irreversible excitation falls with q (real q ~ 1e-28) and T.  Earth-heating bound h < 1.6e-31 per density per insertion, one
insertion per cell per ~4e59 ticks (c_thresholds.py of sim_dec20_C).

TWO SETTINGS
 1D  (f3_ring.c, f3_ring.py; the main one because it reaches small q): ring of N = 16384 cells + 1 spare slot, the 1D tick of F1/F2
     G, C, Sx, C, Sx, C, C with the wilson gadget, the twisted gadget, and no gadget; th = 0.05.  State before the birth: the
     positive-band plane wave of momentum q = 2 pi n / N on the N cells (matter moving along the row that gets the cell).
 2D  (f3_mesh2d.py; vendor/d_ops.py = sim_dec20_C's item D code): 64 x 64 mesh, both gadgets, one column start moved by one row,
     registered ramp only; state = uniform in x with row phase exp(i q y) (matter moving across the rows), as in the critique.

WHAT THE NEW SLOT HOLDS (the same map on both components; L, R = the two row neighbours of the new slot)
   empty   0                                               isometric
   copy    L                                               NOT isometric (norm grows by one cell's density)
   mean    (L + R)/2                                       NOT isometric
   Y       L -> L/sqrt2, new = L/sqrt2                     isometric (sim_tenflow M4b 'copy (Y map)')
   iso26   L -> a L - e R, new = b (L + R), R -> a R - e L isometric; a, b, e = 0.9082, 0.4082, 0.0918 (review rule 26, sim_edge4
           item5/birth.py 'iso' with v/V = 2/3, equal parent volumes)
HOW THE LINK IS MADE (every shift factor through the new slot is  shift_A o Q,  Q a 2x2 unitary on (neighbour, new slot))
   sudden  Q = swap from the first tick
   reg     Q = swap^s = P_sym + e^{i pi s} P_anti          (the registered rule of d_ops.py: O_A (O_A^+ O_B)^s)
   frac    Q = reflection that fixes (1, g):  [[1 - g^2, 2g], [2g, g^2 - 1]] / (1 + g^2), g = s   (M4b's all-pass; a FRACTIONAL
           CELL: the uniform state with amplitude g in the new slot is an exact rest state of the tick at every g)
   schedule s(t) = sin^2(pi t / 2T), t = 1..T.
READINGS (1D; after the last ramp tick, band decomposition on the final ring; 'per density' = times N)
   h      rise of sum_k p_k |E(k)| over the energy before the birth          (the Earth-heating quantity)
   high   weight at |E| > 0.55                                               (above the walk's low band; doublers start at 1.2)
   neg    weight in the negative band with |E| <= 0.55
   back   weight in the positive low band moving against q                   (elastic back-scatter: drag, not heat)
   closed cycle (in over T, out over T, slot removed): h and what is left in the slot.

REGISTERED BY THE PLAN / CRITIQUE (who = 'plan')
 P1  2D, born full (copy), registered ramp, q = 0.098: excitation x cells grows with T (critique: 1.3, 8.5, 21.6 at T = 16, 64, 256).
     Tolerance: each within 15 %.
 P2  A rule exists whose irreversible excitation falls with q and with T.

MY OWN EXPECTATIONS (who = 'mine'), fixed before the run; gadget ticks unless said otherwise
 M1  empty + sudden: h between 0.5 and 3 at every q; high >= 0.3 per density.        (D: h = 1.35; M4b: 1.47)
 M2  copy + sudden: h = 0 at q = 0 (<= 1e-9) and h ~ q^2 (log-slope 1.7 .. 2.3 for q between 1.5e-3 and 0.1): the copied value has
     the phase of its neighbour, a phase kink of size q.  At q = 1e-28 that is ~1e-56: cold, but the map is not an isometry.
 M3  Y and iso26 + sudden: h >= 0.02 at q = 0 (an amplitude notch of one cell's density cannot be avoided by a local isometry),
     and h changes by less than a factor 2 for q <= 0.1.  So rule 26's split, as it stands, is hot.
 M4  copy + reg ramp: h <= 1e-9 at q = 0 for every T (exact rest state); at q = 0.098 the back-scattered or excited weight GROWS
     with T (ratio T = 256 over T = 16 at least 2): slower is worse, as the critique found in 2D.
 M5  empty + frac ramp (the candidate): at q = 0, h falls with T with a log-slope <= -1.5 between T = 64 and 1024, high <= 1e-4 per
     density at T = 1024; at q = 0.0245 the heat does not grow with T (|h(1024)| <= 2 |h(64)| + 1e-6) and
     |h(q, T = 256) - h(0, T = 256)| falls at least as q^1.5 between q = 0.098 and 6e-3.
 M6  empty + frac, closed cycle: left in the slot <= 1e-3 per density at T >= 64; |h_cycle| <= 3 |h_one way| + 1e-6.
 M7  empty + reg ramp: stays hot: high >= 0.1 per density at T = 1024 (D: 0.58 in 2D).
 M8  without gadget the same ordering of rules holds (M1, M3, M5 at q = 0 within a factor 3 of the gadget ticks' h).
 M9  2D, sudden, per density: empty excites ~1 cell (0.9 .. 1.1; D found 0.99976), copy 0 by construction (<= 1e-9), Y between 0.1
     and 0.25 (1 - (1 + sqrt2)^2/... for one split cell: 0.172), iso26 between 0.05 and 0.15 (0.101), each the same for q = 0 and 0.4
     within 30 %.
 VERDICT RULE (registered): a rule 'keeps insertion cold' if (i) it is an isometry, (ii) at q = 0 its h falls as a power of T that
     reaches 1.6e-31 within 4e59 ticks, and (iii) its q-dependent part at the smallest two q falls at least as q^1.5 and does not
     grow with T.
"""
ISO26 = dict(a=0.9082482904638631, b=0.408248290463863, e=0.09175170953613698)
N_RING, TH, RHO = 16384, 0.05, 0.3
Q_MODES = (0, 1, 4, 16, 64, 256, 1024)                        # q = 2 pi n / N: 0, 3.8e-4, 1.5e-3, 6.1e-3, 0.0245, 0.098, 0.393
T_LIST = (4, 16, 64, 256, 1024)
E_CUT = 0.55
P1_VALUES, P1_TOL = {16: 1.3, 64: 8.5, 256: 21.6}, 0.15
M1_H, M1_HIGH = (0.5, 3.0), 0.3
M2_ZERO, M2_SLOPE = 1e-9, (1.7, 2.3)
M3_FLOOR, M3_FACTOR = 0.02, 2.0
M4_ZERO, M4_GROWTH = 1e-9, 2.0
M5_SLOPE, M5_HIGH, M5_GROW, M5_QEXP = -1.5, 1e-4, 2.0, 1.5
M6_LEFT, M6_FACTOR = 1e-3, 3.0
M7_HIGH = 0.1
M8_FACTOR = 3.0
M9 = dict(empty=(0.9, 1.1), copy=1e-9, Y=(0.1, 0.25), iso26=(0.05, 0.15), same=0.30)
EARTH_H_MAX, EARTH_TICKS = 1.6e-31, 4e59
Q_REAL = 1e-28

if __name__ == '__main__':
    import hashlib, os, time
    here = os.path.dirname(os.path.abspath(__file__))
    stamp = os.path.join(here, 'results', 'prereg_f3_written.txt')
    if not os.path.exists(stamp):
        src = open(os.path.abspath(__file__), 'rb').read()
        open(stamp, 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '  md5 of prereg_f3.py as registered: ' + hashlib.md5(src).hexdigest() + '\n')
        open(os.path.join(here, 'results', 'prereg_f3_as_registered.py.txt'), 'wb').write(src)
    print(open(stamp).read().strip())
