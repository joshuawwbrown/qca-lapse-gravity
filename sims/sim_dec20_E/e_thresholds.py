"""PRE-REGISTRATION for item E of ../plans/round_dec20_plan.md (V2: k-space census of a four-component 3D walk only; E2/E3 cut).
Written BEFORE e_census.py was run (results/thresholds_written.txt).  Seen beforehand: sim_dec20_critique/e1_check.py (source, not rerun),
the 2D results of sim_wilson / sim_wilson_y, and today's sim_dec20_C/results/c1_band.txt (2D: free-fall shift 0.5646 th = a Wilson-type k^2 mass).
All expectations below are 'mine' (hand algebra) unless marked.

Matrices: alpha_d = [[0, s_d], [s_d, 0]], beta = diag(1, 1, -1, -1), X = the fifth anticommuting matrix (alpha_1 alpha_2 alpha_3 beta up to a phase).
S_d = exp(-i k_d alpha_d) (two components hop +1, two hop -1 along d), C = exp(-i th beta).
Ticks:  T0 = prod_d [S_d C S_d C]  (the critique's tick4; x first);   T1 = prod_d [S_d C]  (one hop per axis);
gadget on axis d (bond-swap form of sim_wilson_y, placement B: prod_d [S_d C S_d C G2_d]):
   La_d(k) = e^{-ik/2} exp(-i (k/2) alpha_d),  g_d(k) = La_d(k) R La_d(-k) R^-1,  G2_d = g_d(k) g_d(-k),
   R = exp(-i rho beta)  'wilson' (the 2D gadget carried over)   or   R = exp(-i rho X)  'twisted' (new: the swap angle sits on the fifth matrix).
"""
RHO = 0.3
THETAS = (0.0, 0.003125, 0.0125, 0.05)
GRID = 48                        # k points per axis for the census (includes 0, +-pi/2, pi)
E_2COMP = 1e-3                   # critique: the two-component walk (z shift on sigma_z) has |E| <= this somewhere in |k| < 0.6 at th = 0.05 (no rest gap)
E_REST = 1e-12                   # T0: E(0) = 6 th;  T1: 3 th;  with either gadget on T0: 6 th (G2(0) = 1)
E_CORNER = 1e-10                 # T0 at the 64 points k_d in {0, +-pi/2, pi}: with n = number of components at +-pi/2, the eigenphases are
#                                  (-1)^n exp(-+ i 2 (3 - n) th): 8 copies at 6 th (n = 0), 24 points at 2 th (n = 2, LIGHTER than the particle),
#                                  n = 1 at pi -+ 4 th, n = 3 at pi.   [S C S C = -1 at k = pi/2, = C^2 at k = pi]
E_MIN_T0 = 1e-9                  # so on the grid the smallest |E| outside the box |k_d| < pi/4 is 2 th at th = 0.05
E_SPIN = 1e-9                    # guess: the two positive branches of T0 stay degenerate on the whole grid (no birefringence).  Low confidence.
E_ISO = 1e-6                     # T0 and both gadget ticks: c_eff = sqrt(E0 E'') equal in 13 lattice + 50 random directions to this (relative), th <= 0.05
E_C0 = 1e-6                      # c_eff = 2 at th = 0 for all three
E_GAP = 0.4                      # both gadget ticks, rho = 0.3: smallest |E| outside the box >= this for th <= 0.05 (2D had 0.62)
E_GAMMA_WILSON = (0.2, 0.6)      # 'wilson': (c_eff / 2 - 1) / th at th = 0.003125 (2D: 0.278): the free-fall shift and limiting-speed problem persists in 3D
E_GAMMA_TWISTED = 0.02           # 'twisted': |(c_eff / 2 - 1) / th| <= this: a k^2 term on X does not multiply the mass (E^2 = (6 th)^2 + (w k^2)^2 + 4 k^2),
#                                  so the th-linear speed shift is absent.  This is the design claim of the census.
if __name__ == '__main__':
    import os, time, hashlib
    here = os.path.dirname(os.path.abspath(__file__))
    stamp = os.path.join(here, 'results', 'thresholds_written.txt')
    if not os.path.exists(stamp):
        open(stamp, 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '  md5 ' + hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest() + '\n')
    print(open(stamp).read().strip())
