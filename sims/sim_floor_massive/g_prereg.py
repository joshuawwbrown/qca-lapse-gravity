"""PRE-REGISTRATION for Plan G (sim_floor_massive): the seam-scattering floor for MASSIVE packets (coin world: coin angle th before
every shift, hop unslowed; f = 1 at one seam).  Written BEFORE any scattering calculation of this study (results/prereg_written.txt).
Seen beforehand: sim_floor/results/f1.txt (massless: sigma_G = q/4, H ~ q^1/2, X/M floor 2.102e-8 (S-cos-12), 7.881e-9 (S-cos-16),
Y ~ q^3), sim_splice/results/s1.txt section 5 (time domain, th = 0.2, 0.1, v = 0.13 .. 0.49: sigma_gamma = 0.19 .. 0.20 q in the
de Broglie q; sigma_inter falling with q with slope 1.1 .. 1.9).  Everything below is mine, not given by the caller.

THE WALK.  Tick = Sy C Sy C Sx C Sx C (rightmost first), C = diag(e^-ith, e^+ith) on (p1, p2); seam matrix S (same as sim_floor)
acts on the post-coin movers of rows -1 / 0 at each of the two y substeps.  Valleys: G, X, Y, M keep the SAME rest energy 4 th
(Sx(pi) = -1 squares away); the four H valleys (+-pi/2, +-pi/2) stay MASSLESS (Sx(pi/2) C Sx(pi/2) C = -1).
Near G: (w/2)^2 = (2 th)^2 + q^2, so m = 2 th, c = 2 rows per tick, u = q/(2 th) = gamma v, T := (E - m)/q = tanh(rapidity/2) ~ v/2.

ANALYTIC EXPECTATION (mine)
 Source: J 1 = 1 holds for any th, so the rest state is exact and only the anti-rest part (a - b) of the wave sees the core;
   |a - b|^2 / flux = (E - m)/q = T.  The source spinor (du, dd) itself is rest-like (Q_u = Q_d = -1/2).
 G valley (no flux): the source drives the LARGE component of the outgoing wave, density of states (E + m)/2:
       sigma_G = T (E + m)/4 = q/4 in the de Broglie wavenumber, at every speed and mass.  (As sim_splice saw at v >= 0.13.)
 X/M valleys (half flux tube, massive with the same mass): for a generic core boundary condition the singular r^-1/2 partial wave
   is suppressed for slow particles (large component at the core ~ v instead of 1/v), so  sigma_X ~ F_X x O(1) x T^2  (~ v^2/4):
   the floor does NOT stay for slow matter; it is recovered at v -> c.  At fixed v it is independent of the mass (scale-free) once th << 1.
   Rival: fine-tuned core (small component vanishing): sigma_X = F_X at every speed.
 H valleys (massless, flux 1/4): always open at energy w ~ 4 th; sigma_H ~ T x sigma_H(massless wave of the same frequency)
       = T c_H (w/2)^(1/2):  linear in v at fixed mass, ~ th^(1/2) at fixed v.  A nucleon scattered there turns into a massless
       excitation: the whole rest energy is at stake, not m v^2  ->  tighter bound for this channel (below).
 Y valley: needs the two row classes to differ; massless q^3; massive: not derived (expect <= sigma_G).
 Single channel (narrow ring): R0 (2N + 1)^2 = 1 as for light (no 1/v^2 growth: the source is ~ v).

DESIGN (fixed here).  Frequency domain, one seam, ring N below / N + 1 above, M = 4.125 de Broglie wavelengths around the ring
 (N = multiple of 4 near 2 pi M / q, as sim_floor), wave along the columns; rules S-cos-12, S-cos-16.  q = 2 th u.
   V1  speed scan, th = 0.1:     u = 0.5 / 2^n, n = 0 .. 12   (v = 0.45 c .. 1.2e-4 c)
   V2  speed scan, th = 0.0125:  u = 0.5 / 2^n, n = 0 .. 9
   T1  mass scan,  u = 0.125:    th = 0.2 / 2^j, j = 0 .. 11
   T2  mass scan,  u = 0.5/64:   th = 0.2 / 2^j, j = 0 .. 7
   C   bending geometry (oblique, 68 deg): M = 16.125, m_in = 15, th = 0.1, u = 0.125, 0.5/32, 0.5/256
   D   single channel: N = 256, th = 0.1, u = 0.1, 0.01, 0.001, 0.0001 (S-cos-16)
   R   th = 0 with the new code on sim_floor's rings (regression against f1.json), dense solve, one time-domain packet (th = 0.2),
       rest state in the time domain (th = 0.1, 0.2; 50 ticks).
 Readings as sim_floor (cells per start); 'last decade' = the last 4 points of a scan (factor 8).

HYPOTHESES (windows fixed here)
 P1  sigma_G / q within 5 % of 0.3077 (the massless value on this ring) in every run with q <= 0.0125; slope of sigma_G in u (V1) 1 +- 0.05.
 P2  X/M, speed: slope of sigma_X in u over the last decade of V1 and V2 within 2 +- 0.3.   Rival P2r: within +-0.15 (floor stays).
 P2b sigma_X <= 1.5 F_X(massless) in every run (so below 2.3e-6).
 P3  X/M, mass: slope of sigma_X in th over the last decade of T1 and T2 within +-0.15; sigma_X / (F_X T^2) at the smallest th in 0.1 .. 10.
 P4  H: slope of sigma_H in u over the last decade of V1, V2 within 1 +- 0.2; slope in th over the last decade of T1, T2 within 0.5 +- 0.15;
     sigma_H / (T c_H sqrt(w/2)) at the smallest th of T1, T2 in 0.3 .. 3   (c_H = 1.757e-6, 1.986e-7 from f1.txt).
 P5  Y: sigma_Y <= sigma_G in every run; slope in u over the last decade of V1 >= 0.8.
 P6  no anomalous reflection: run D, R0 (2N + 1)^2 within 10 % of 1 at u <= 0.01 (rival: slope in u <= -1);
     total non-forward loss sigma_tot: slope in u over the last decade of V1 >= 0.9 (it vanishes with speed; no trapping floor).
 P7  bending geometry: sigma_G_tr / q within 15 % of 0.2723 (sim_floor, same ring); sigma_X and sigma_H within a factor 2 of the
     along-the-columns run at the same th, u.
 Rest state: residual after 50 ticks <= 1e-12 (time domain).  Regression: th = 0 readings = f1.json within 1e-6 relative.

ARITHMETIC REGISTERED (Planck cells 1.616e-35 m)
 nucleon: Compton wavenumber 7.69e-20 per cell -> th = 3.85e-20; Earth orbit v = 29.78 km/s -> u = 9.93e-5, q = 7.6e-24, T = 4.97e-5.
 kappa(nucleon) = q/4 + sigma_X(law) + sigma_H(law) + sigma_Y(law), laws = the fitted small-u, small-th forms above.
 Heating bound: kinetic energy at stake 2.3e-6 (sim_tenflow m2.txt: 47 TW / 2.08e19 W).  For the H channel the rest energy is at stake:
   bound 2.3e-6 x (v/c)^2 = 2.3e-14, and separately the nucleon lifetime 1 / (2 sigma_H Omega (v/c)^2) against invisible-decay limits
   (~1e30 yr, recalled, not looked up).
 Drag: 1/tau = 2 kappa_tr Omega (v/c)^2, da/a per year = -2/tau, Moon about the Earth (Omega 2.662e-6 /s, v 1022 m/s; nucleon u = 3.41e-6),
   against |da/a| <= 1.5e-14 per year (lunar ranging, Gdot/G = (-5.0 +- 9.6)e-15 /yr as in sim_edge2/thresholds.py) -> kappa_tr < 3.8e-6.
 Verdict rule: the graded-mesh resolution survives for matter if kappa(nucleon) is below every bound above for S-cos-12 and S-cos-16;
   extrapolation distance in th and u is stated next to it.
"""
import os, time
HERE = os.path.dirname(os.path.abspath(__file__))
RULES = ['S-cos-12', 'S-cos-16']
M_MAIN = 4.125
V1 = dict(th=0.1, n=range(13)); V2 = dict(th=0.0125, n=range(10))
T1 = dict(u=0.125, j=range(12)); T2 = dict(u=0.5/64, j=range(8))
C_RUN = dict(M=16.125, m_in=15, th=0.1, u=(0.125, 0.5/32, 0.5/256))
D_RUN = dict(N=256, th=0.1, u=(0.1, 0.01, 0.001, 0.0001))
FX = {'S-cos-12': 2.102e-8, 'S-cos-16': 7.881e-9}
CH = {'S-cos-12': 1.757e-6, 'S-cos-16': 1.986e-7}
BOUND = 2.3e-6
if __name__ == '__main__':
    stamp = os.path.join(HERE, 'results', 'prereg_written.txt')
    if not os.path.exists(stamp):
        open(stamp, 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '\n')
    print(open(stamp).read().strip())
