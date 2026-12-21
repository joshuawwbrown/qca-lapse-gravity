"""PRE-REGISTRATION for Plan F (sim_floor): does the loss at one mesh seam keep falling as q -> 0, or is there a q-independent floor?

Written 2026-12-15 BEFORE any scattering calculation of this study was run (results/prereg_written.txt holds the time).  Running
this script only does algebra on the rule matrices (results/prereg_algebra.json).  Seen beforehand: sim_splice/results/s1.txt
(intra-valley 0.203 q per start along the columns, about 0.35 q per radian across them; inter-valley slopes 0.26 .. 1.66 per halving,
flattening; 'reflect' stays at 1 cell).  Everything below marked (mine) is derived here, not given by the caller.

THE WALK (th = 0), in the basis a = p1 - i p2 (moves up), b = p1 + i p2 (moves down), per tick and per row momentum k:
   (a, b) -> R(2k) (a, b)  [the two x substeps; R = rotation, c = cos 2k, s = sin 2k],  then a moves up 2 rows, b down 2 rows.
   cos W = cos 2k_x cos 2k_y: eight massless cones (valleys): G (0,0), X (pi,0), Y (0,pi), M (pi,pi), H (+-pi/2, +-pi/2).
   Rows of equal parity form two independent classes; the seam is crossed once per y substep by one class each.

ANALYTIC RESULT (mine)
 1. Two exact linear facts about every rest-exact rule: J is orthogonal (probability) and J 1 = 1 (rest state), so also 1^T J = 1^T:
    the charge C = sum over cells of (a + b) is conserved as well as the probability.
 2. Static sources.  A uniform up-mover of amplitude 1 meets L parents and leaves on L + 1 children.  With du = out_children - 1 and
    dd = out_parents:   C:   sum(du) + sum(dd) = -1  (one more cell above: the Burgers vector, a count, not a property of the splice)
                        probability:   sum(du) = -(1 + sum du^2 + sum dd^2)/2  ->  -1/2 for a smooth splice.
    So a long wave sees a point source (Q_u, Q_d) = (-1/2, -1/2) + O(1/L);  'reflect' has (-1, 0).  For a general incident spinor
    the source is (a0 - b0)(du, dd): only the anti-rest-state part of the wave sees the core.
 3. Radiation of a point source at the seam into one cone (half-space reflection amplitude Gamma = i tan(theta/2), theta from the
    column direction):  dP/dtheta = (q/pi) |d_u cos(theta/2) -+ i d_d sin(theta/2)|^2  (up / down),  total  q (|d_u|^2 + |d_d|^2).
    Incident flux 2 per column and tick, so
        INTRA-VALLEY:  sigma_G = q (Q_u^2 + Q_d^2)/2 = q/4 cells per start for every splice (isotropic, q/(8 pi) per radian of angle),
                       q/2 for 'reflect'.   -> 0 linearly with q: NO floor.   (sim_splice measured 0.203 q and 0.404 q on a ring 4.07
                       wavelengths wide with a tapered reading: the factor 2 between them is this ratio.)
        On a ring of N columns the same sources give, per open channel m (sin theta_m = m lambda / N), a fraction 1/(4 N^2 cos theta_m)
        up and the same down; m = 0 down is the Fresnel reflection of an index step N -> N + 1: 1/(2N + 1)^2.
 4. Wave across the columns (incidence angle phi from the columns, k.b = q sin phi): on top of the core source there is the phase
    slip k.b along the half row beyond the start (Aharonov-Bohm amplitude sin(phi)/(2 sin(Theta/2)), transport cross-section
    q sin^2(phi)/2 on its own).  Its interference with the core source is -q sin^2(phi)/2 in the transport-weighted sum, so
        sigma_tr,G = q/4 for EVERY incidence angle;  loss per radian of bend kappa = sigma_tr/b = q/4  (bend rate = start density x b).
    Rival registered: no cancellation, sigma_tr = q/4 + q sin^2(phi)/2 (0.75 q at grazing).
 5. INTER-VALLEY.  A valley at K sees the start as a flux tube alpha = K.b/2pi (b = one column): G, Y: 0;  H: 1/4;  X, M: 1/2.
    For a massless Dirac wave around a flux alpha the critical partial wave has one component ~ r^-nu at the core,
    nu = min(alpha, 1 - alpha), so the density of states at the core goes like q^(1 - 2 nu) instead of q:
        H (nu = 1/4):   sigma_H ~ c_H |source at +-pi/2|^2 q^(1/2)
        X, M (nu = 1/2): sigma_X ~ c_X |source at pi|^2 q^0          <- a q-INDEPENDENT FLOOR (zero-energy r^-1/2 resonance of the half flux;
                         on the seam: 1 - sHsH has the null functions |x|^-1/2, H = Hilbert transform, s = sign across the start)
        Y (nu = 0):      ~ q x (matrix element ~ q)^2 = q^3 (it needs the two row classes to differ, which costs a phase q)
    'reflect' (source -1 on one cell, all Fourier components 1) is the same mechanism at full strength: floor about 1 cell (seen).
    The floor is not removed by a long wavelength; it is only as small as the splice's Fourier component at k_x = pi.
 6. Expected small-q law for one start:  sigma(q) = F_X + c_H q^(1/2) + q/4 + O(q^3),  F_X and c_H set by the Fourier tail of the splice.
 Not derived: the constants c_X, c_H (they depend on the core); the massive walk.

NUMERICAL DESIGN (fixed here)
 Method: frequency-domain scattering at one seam.  Ring of N parent columns below, N + 1 above, one start; exact half-space reflection
   operators Gamma(k) of the regular mesh (outgoing or decaying), the seam matrix S (splice block J, plain hops elsewhere);
   unknowns = seam inputs of the two row classes; solved iteratively with FFTs, checked against a dense solve and against the
   time-domain C stepper of sim_splice (copied) at moderate q.  Accuracy check on every run: flux balance (all outgoing channels = incident).
 Ring: N = multiple of 4 nearest to 2 pi M / q_target, q = 2 pi M / N exactly, M = integer + 1/8 (no channel of any valley at grazing);
   the same M at every q, so the family is self-similar and a floor shows as sigma independent of q, a power law as a straight line.
 Readings (cells per start = channel flux x N cos(phi) / incident flux):
   sigma_G    G-box channels (|k| < pi/4) other than the incident one going up; sigma_G_tr the same weighted by 1 - cos(angle to the incident ray)
   sigma_Y    the part of the G-box channels with opposite sign on the two row classes
   sigma_H    channels with |k -+ pi/2| < pi/4;   sigma_X  channels with |k - pi| < pi/4 (X and M together)
   R0         fraction reflected into the incident channel
 Runs:
   A  along the columns (phi = 0), M = 4.125, q_target = 0.4 / 2^n, n = 0 .. 15 (q = 0.4 .. 1.2e-5; at least n <= 7, q = 0.003, is required;
      larger n as far as 2 cores allow), rules reflect, S-lin-8, S-cos-8, S-cos-12, S-cos-16, S-gauss-16.
   B  ring width: M = 4.125, 8.125, 16.125, 32.125 (and 64.125 if affordable) at q_target = 0.0125 and 0.0015625, rules S-cos-8, S-cos-16, reflect.
   C  bending geometry (oblique incidence), M = 32.125: incident channel m_in = 0, 8, 16, 24, 28, 31 (phi = 0 .. 75 deg) at q_target = 0.0125
      and 0.003125, rules S-cos-8, S-cos-16; M = 64.125, m_in = 0, 32, 56, 62, 63 (phi up to 79 deg) at q_target = 0.0125, rule S-cos-16.
      and a q scan at fixed angle: M = 16.125, m_in = 15 (phi = 68 deg), q_target = 0.4 / 2^n, n = 0 .. 10, rules S-cos-8, S-cos-12, S-cos-16.
   D  single-channel regime (fixed N = 256, q = 1e-2 .. 1e-5), rule S-cos-16: Fresnel check.

HYPOTHESES (all mine; windows fixed here)
 F1  intra-valley, run A: log-slope of sigma_G in q over the last decade within 1 +- 0.05 for every rule; sigma_G(S rules)/sigma_G(reflect)
     = 0.5 within 5 %; the S rules agree with each other within 3 % at q <= 0.003.
 F2  intra-valley value: sigma_G / q at the smallest q, largest M of run B, within 20 % of 1/4 (S rules) and 1/2 (reflect);
     run D: R0 (2N + 1)^2 within 10 % of 1.
 F3  bending geometry, run C: sigma_G_tr / q within 25 % of 1/4 at every angle (largest M); the rival 1/4 + sin^2(phi)/2 is rejected if
     sigma_G_tr / q at phi >= 60 deg is below 0.45.  Run C q scan: log-slope of sigma_G_tr over the last decade within 1 +- 0.1.
 F4  H valleys: log-slope of sigma_H over the last decade of run A within (0.35, 0.65).
 F5  X/M valleys: log-slope of sigma_X over the last decade of run A within (-0.15, 0.15): the FLOOR; it is present in both geometries
     (run C q scan: same window), and F_X / (|du(pi)|^2 + |dd(pi)|^2) lies between 0.1 and 3 for every rule (rough; 'reflect' about 1).
 F6  Y valley: log-slope >= 2.5 wherever sigma_Y is above 1e-13.
 F7  no-floor rival: every inter-valley slope over the last decade >= 0.7.  F5 and F7 cannot both hold.
 Verdict rule: a floor is declared if F5 holds for S-cos-12 and S-cos-16 in run A (value = sigma_X at the smallest q, uncertainty = its
   range over the last decade and over the ring widths of run B); it sinks the graded-mesh resolution if that value exceeds 1e-6.
"""
import json
import os
import time

import numpy as np

import f_rules as R

HERE = os.path.dirname(os.path.abspath(__file__))
RULES_A = ['reflect', 'S-lin-8', 'S-cos-8', 'S-cos-12', 'S-cos-16', 'S-gauss-16']
M_A, N_HALVINGS_MIN, N_HALVINGS_MAX = 4.125, 7, 15
BOUND = 2.3e-6


def ring(M, q_target):
    N = 4*int(round(2*np.pi*M/q_target/4))
    return N, 2*np.pi*M/N


def algebra(rule):
    if rule == 'reflect':
        du, dd = np.array([-1.0]), np.zeros(0)
    else:
        du, dd = R.sources(rule)
    out = dict(L=len(dd), Qu=float(du.sum()), Qd=float(dd.sum()), sum_sq=float((du**2).sum() + (dd**2).sum()))
    for name, K in (('pi', np.pi), ('+pi/2', np.pi/2), ('-pi/2', -np.pi/2)):
        fu = (du*np.exp(-1j*K*np.arange(len(du)))).sum()
        fd = (dd*np.exp(-1j*K*np.arange(len(dd)))).sum() if len(dd) else 0.0
        out['D_' + name] = float(abs(fu)**2 + abs(fd)**2)
    out['born_sigma_G_over_q'] = (out['Qu']**2 + out['Qd']**2)/2
    return out


if __name__ == '__main__':
    stamp = os.path.join(HERE, 'results', 'prereg_written.txt')
    if not os.path.exists(stamp):
        with open(stamp, 'w') as f:
            f.write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '\n')
    res = {}
    print('algebra on the rule matrices (no wave):  Q_u + Q_d = -1 exactly;  D_K = |du(K)|^2 + |dd(K)|^2')
    print('rule          L   Q_u        Q_d        Q_u+Q_d+1   (Qu^2+Qd^2)/2   D_pi        D_+pi/2     D_-pi/2')
    for rule in RULES_A + ['S-cos-24', 'S-cos-32', 'S-gauss-24', 'S-lin-32']:
        a = algebra(rule)
        res[rule] = a
        print(f"{rule:12s} {a['L']:3d}  {a['Qu']:+.6f}  {a['Qd']:+.6f}  {a['Qu'] + a['Qd'] + 1:+.1e}    {a['born_sigma_G_over_q']:.5f}       "
              f"{a['D_pi']:.3e}   {a['D_+pi/2']:.3e}   {a['D_-pi/2']:.3e}")
    with open(os.path.join(HERE, 'results', 'prereg_algebra.json'), 'w') as f:
        json.dump(res, f, indent=1)
