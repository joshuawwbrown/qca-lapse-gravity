"""PRE-REGISTRATION, item F2 (twisted gadget, 1D two-component sigma_y version, and the cosmic-ray arithmetic).
Written after F1's runs were started and before any F2 code of this folder was run.  `python3 prereg_f2.py` writes the stamp.
Plan: round_dec21_plan.md V2, F2: (a) limiting speed, (b) free-fall shift, (c) doubler gaps, (d) composite weight, including k >> th
(E(k) - E(-k) = -0.66 th k|k| in 1D; 3D palindromic + twisted splits the spin branches by 0.15 / 0.075 / 0.049 th k^2 on
(100)/(110)/(111)); quantify at cosmic-ray k; light's alpha k^2 (0.149) -> vacuum-Cherenkov-type bound on the tick / alpha.  No 2D build.

Tick: C C Sx C Sx C G (bandlib.Tick('c1', 'twisted', 0.3)); 'wilson' and no gadget alongside.  Units: c = 2 cells per tick, rest
energy 4 th, proton coin angle th_N = m c^2 tick / (4 hbar), momentum of a particle of energy E: k = E tick / (2 hbar).

REGISTERED BY THE PLAN / CRITIQUE (who = 'plan')
 P1  No first-order speed shift with the twisted gadget.
 P2  1D: E(k) - E(-k) = -0.66 th k|k| at k >> th (critique).            tolerance: coefficient in [-0.72, -0.60] for k in [0.03, 0.1]
 P3  3D palindromic + twisted: spin-branch splitting 0.15 / 0.075 / 0.049 th k^2 on (100)/(110)/(111) (critique).   tolerance 10 %
 P4  Light with the gadget: v/2 - 1 = alpha k^2, alpha = 0.149 on axis.                                             tolerance 0.004
 P5  A proton outruns soft light above ~7-9e18 eV at a Planck tick (critique arithmetic).
 (d) composite weight under the twisted gadget is F1's table (same code path); F2 only reports it.
"""
RHO = 0.3
P2_COEF = (-0.72, -0.60)
P3_SPLIT = {'100': 0.15, '110': 0.075, '111': 0.049}
P3_TOL = 0.10
P4_ALPHA, P4_TOL = 0.149, 0.004
P5_RANGE_EV = (7e18, 9e18)

"""MY OWN EXPECTATIONS (who = 'mine'), fixed before the run
 M1  (a) k = 0: c_eff^2 / c^2 - 1 with the twisted gadget EQUALS the value without gadget (critique tables show 0.976393 for both at
     th = 0.1) to 1e-6, and is second order: |c_eff/c - 1| <= 2 th^2 for th <= 0.1.  Wilson: c_eff/c - 1 = 0.282 th (+-0.005).
 M2  (a) k >> th: the massive walker's group speed against light of the same |k|: v(+-k)/v_light(|k|) - sqrt(1 - (E0/E)^2) has no
     k-independent first-order term (|even part| <= 0.02 th) and an odd part -+ a th |k| with a in [0.25, 0.42] (from P2: 0.33).
 M3  (b) free-fall factor at rest F = (dE0/dln th / E0) c_eff^2 / c^2: twisted |F - 1| <= 3 th^2 (no first-order shift; wilson
     F - 1 = 0.5646 th to 2 %).  Moving packets: (dE/dln th)(k) differs between +k and -k by a relative amount <= 1.0 th |k| / ... i.e.
     the odd part of dE/dth / (16 th / E) is within [-1.0, 1.0] |k| for k in [0.03, 0.1] (reported, loose).
 M4  (c) the smallest energy outside |k| < pi/4 is the same for the two gadgets to 2 % and >= 0.4 at rho = 0.3, th <= 0.05.
 M5  Cosmic rays.  The twisted gadget's own terms scale as th k: at 1e20 eV and a Planck tick |dv/c| < 1e-26 (1D odd term and the 3D
     spin split), far below the 1e-23 Coleman-Glashow scale.  What does not pass is light's alpha k^2, which either gadget has:
     threshold E_th = (2/alpha)^(1/4) sqrt(m c^2 hbar / tick) = 6.5e18 eV at a Planck tick (registered [6.0e18, 7.0e18]; the plan's
     7-9e18 used sqrt(2 m E_Planck) in one place), found again by a direct 60-digit evaluation of the band at th_N within 2 %.
     Protons of 1e20 eV then need  tick <= 4.2e-3 t_Planck  (registered [3.5e-3, 5.0e-3]), or alpha <= 2.7e-6 at a Planck tick
     (registered [2.0e-6, 3.5e-6]).  Iron nuclei (A = 56, same speed threshold per nucleus mass): 56 times weaker.
 M6  Kinematic check of the threshold in the band itself (no expansion): the smallest k at which E(k) - E(k - q) = E_light(q) has a
     solution q > 0 equals the k where the massive group speed reaches 2, within 2 % at th = 1e-3 and 1e-2 (both gadgets).
"""
M1_SAME, M1_SECOND, M1_WILSON = 1e-6, 2.0, (0.282, 0.005)
M2_EVEN, M2_ODD = 0.02, (0.25, 0.42)
M3_SECOND, M3_WILSON = 3.0, (0.5646, 0.02)
M4_SAME, M4_GAP = 0.02, 0.4
M5_DV, M5_ETH, M5_TICK, M5_ALPHA, M5_DIRECT = 1e-26, (6.0e18, 7.0e18), (3.5e-3, 5.0e-3), (2.0e-6, 3.5e-6), 0.02
M6_TOL = 0.02
E_COSMIC_EV = 1e20                                           # plan: 'observed ~1e20 eV cosmic rays'

if __name__ == '__main__':
    import hashlib, os, time
    here = os.path.dirname(os.path.abspath(__file__))
    stamp = os.path.join(here, 'results', 'prereg_f2_written.txt')
    if not os.path.exists(stamp):
        src = open(os.path.abspath(__file__), 'rb').read()
        open(stamp, 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '  md5 of prereg_f2.py as registered: ' + hashlib.md5(src).hexdigest() + '\n')
        open(os.path.join(here, 'results', 'prereg_f2_as_registered.py.txt'), 'wb').write(src)
    print(open(stamp).read().strip())
