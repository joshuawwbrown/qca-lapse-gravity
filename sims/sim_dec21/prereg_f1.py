"""PRE-REGISTRATION, item F1 (composite universality with the doubler gadget).  Written before any F1 code of this folder was run.
Plan: ../plans/round_dec21_plan.md, section 'Version 2 after Fable critique'.  `python3 prereg_f1.py` writes the stamp.

Setting.  Two walkers on a line, tick of sim_dec20_C/c1_pair.py:  C C Sx C Sx [bond] C G  (G = bond-swap gadget, rho = 0.3;
'wilson' = swap angle about the coin axis, 'twisted' = about sigma_y).  Bond B = 1 + (e^{i Phi} - 1) P, P a projector on local
two-walker states, Phi NOT slowed by the clock factor.  Exact bound-state condition (critique's tmat.py, generalised here to any
bond vector):  cot(Phi/2) = <phi| -i (A + lam)(A - lam)^-1 |phi>,  A = free two-walker tick, lam = e^{-iE}.
beta = 1 - E_b / (2 E_1);  weight ratio W/w1 = (dlnE_b/dln th) / (dlnE_1/dln th);  inertia ratio I = E_b E_b'' / (E_1 E_1'');
R = a_pair / a_free = (W/w1) I.   'Mixed-sign weight' of a bond vector = its norm on pairs with one walker in the negative band (K = 0).

REGISTERED BY THE PLAN (who = 'plan')
 P1  Some bond form has mixed-sign weight -> 0 with gadgets on.
 P2  With it |(R - 1)/beta| falls at least as th^0.58 (enough at a Planck tick) .. th^0.96 (enough at the 8e-28 m cell bound),
     toward < 3.1e-12 at the nucleon coin angle (th_N = 1.92e-20 Planck tick, 9.51e-13 cell bound; MICROSCOPE 2.7e-15 / 8.6e-4).
 P3  Centred K differences; any K-odd term is reported.
 P4  Control on sim_composite's tick (ungapped, one coin and one hop per step).

CODE CHECKS against stored numbers (who = 'plan'; numbers of sim_dec21_critique/t7_*.txt and sim_composite/results/l1.txt)
"""
RHO = 0.3
TH_N = dict(planck=1.92e-20, cell=9.51e-13)                 # nucleon coin angle (c1_band.txt of sim_dec20_C; recomputed in f1_pair.py)
ETA_NEED = 2.7e-15/8.6e-4                                    # |(R-1)/beta| needed at th_N: 3.1e-12 (MICROSCOPE / critique's d(beta) Ti-Pt)
P_EXP = (0.58, 0.96)                                         # plan: exponents needed (prefactor 1) at the Planck tick / cell bound

CHECK_BETA = [                                               # (kind, th, Phi, beta stored, relative tolerance)
    ('wilson', 0.05, 0.6, 1.6255e-3, 2e-4), ('wilson', 1e-4, 0.6, 1.1775e-7, 2e-3),
    ('twisted', 0.05, 0.6, 1.8487e-3, 2e-4), ('twisted', 1e-4, 1.2, 1.1262e-7, 2e-3)]
CHECK_CONTACT_W = (0.19, 0.22)                               # critique: contact state's mixed-sign weight ~0.205 with either gadget (th = 1e-3)
CHECK_UNGAPPED_W = (4e-6, 2e-5)                              # critique: 9e-6 without gadget (same tick, th = 1e-3; the smaller sector)
CHECK_CONTACT_R = (-2.76, 0.15)                              # critique: contact, wilson, Phi 0.6, th = 1e-3: (R-1)/beta = -2.76 +- 0.15
CHECK_COMPOSITE = [(0.2, 0.959572), (0.1, 0.957722), (0.05, 0.956605), (0.025, 0.955991)]   # sim_composite l1.txt: bond opp, Phi 0.6: E_b / 2m
CHECK_COMPOSITE_TOL = 3e-6
CHECK_RING = 2e-6                                            # new bond: beta from the exact condition against a sparse ring (M = 3072, th = 0.05), relative 2e-3 or abs 2e-6

"""MY OWN EXPECTATIONS (who = 'mine'), with the reasoning, fixed before the run

 M1  Placements and one-walker dressings cannot reach zero.  If the bond vector is a product D(k1)a (x) D(k2)b with D local (any
     position of the contact inside the tick is of this form), zero mixed weight needs D(p)a in one band for every p; with the
     doublers gapped the only gap closing (th -> 0) is at p = 0, where the positive band turns from a (p > 0) to b (p < 0), so a
     continuous D(p)a cannot follow it.  Registered: over all 14 placements, both gadgets, th = 1e-3, the smallest sector weight
     is >= 0.02; and no state in the 4 internal states at r = 0 has weight below 0.02.
 M2  An entangled two-walker bond can.  The same-sign projector (1 + n(p).sigma (x) n(-p).sigma)/2 is rational in e^{ip} when the
     band is even (wilson at any th; twisted at th = 0), so its range has a polynomial (finite-range) basis.  Registered: at
     th = 0 the mixed-weight matrix on the window |r| <= n has an exact null vector (eigenvalue <= 1e-10) for some n <= 16, for
     both gadgets; the window-truncated same-sign contact S_n = Pi_same (ab + ba) cut to |r| <= n has weight falling
     exponentially with n (at least a factor 10 per 4 cells).
 M3  S_n built at th = 0 and used unchanged at th > 0 (a rule that does not know the coin angle): mixed weight ~ th^p, p in
     [1.5, 2.5] (band vectors turn by O(th) at lattice momenta; the Dirac region contributes nothing for ab + ba).
 M4  With S_n: |(W/w1 - 1)/beta| and |(R - 1)/beta| at fixed beta fall as th^p with p in [0.8, 1.3] between th = 1e-2 and 1e-4
     (a term -w(th)/(8 th) ~ th in the bound-state condition).  That meets the plan's 0.58; 0.96 is a coin toss.  Extrapolated to
     th_N: below 3.1e-12 at the Planck tick; at the cell bound within a factor 30 of 3.1e-12 on either side.
 M5  The plain contact (ab, ba) with gadgets: (R - 1)/beta does not fall (critique); registered |(R-1)/beta| >= 1 at th <= 1e-2
     on the fixed-beta lines, both gadgets.
 M6  A bond projected on the positive-energy band (non-local over 1/th cells): zero mixed weight by construction, but the
     negative-band pairs no longer cancel the logarithm of the positive-band pairs, so beta runs with ln th:
     |(W/w1 - 1)/beta| falls slower than th^0.2 between 1e-2 and 1e-4 (i.e. it fails P2).
 M7  K-odd term: v_odd = dE_b/dK at K = 0 is zero for wilson (|v_odd| <= 1e-7) and non-zero for twisted with the plain contact
     (critique: -2.8e-4 at th 0.05, Phi 0.6); for twisted with S_n |v_odd| <= 0.5 beta.
 M8  Control (sim_composite tick, contact on opposite movers): |(R - 1)/beta| ~ th^p with p in [0.7, 1.1] (sim_composite: m^0.9).
"""
M1_FLOOR = 0.02
M2_NMAX, M2_NULL, M2_DECAY = 16, 1e-10, 10.0
M3_EXP = (1.5, 2.5)
M4_EXP = (0.8, 1.3)
M4_CELL_FACTOR = 30.0
M5_FLOOR = 1.0
M6_EXP_MAX = 0.2
M7_WILSON, M7_TWISTED = 1e-7, 0.5
M8_EXP = (0.7, 1.1)

THETAS = (0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125, 1e-3, 3e-4, 1e-4)
BETAS = (0.002, 0.01)
FIT_RANGE = (1e-2, 1e-4)                                     # exponents are least-squares log-slopes over the th values in this range (inclusive of 0.00625 .. 1e-4)

if __name__ == '__main__':
    import hashlib, os, time
    here = os.path.dirname(os.path.abspath(__file__))
    stamp = os.path.join(here, 'results', 'prereg_f1_written.txt')
    if not os.path.exists(stamp):
        src = open(os.path.abspath(__file__), 'rb').read()
        open(stamp, 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '  md5 of prereg_f1.py as registered: ' + hashlib.md5(src).hexdigest() + '\n')
        open(os.path.join(here, 'results', 'prereg_f1_as_registered.py.txt'), 'wb').write(src)
    print(open(stamp).read().strip())
