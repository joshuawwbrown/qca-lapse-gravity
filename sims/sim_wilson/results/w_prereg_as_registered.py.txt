"""PRE-REGISTRATION, Plan W (sim_wilson): a Wilson-type term against the massless H valleys (fermion doubling) of the coin-world walk.
Written BEFORE any scattering / time-domain / regression run of this study (results/prereg_written.txt).  Seen beforehand:
sim_floor_massive/results/g1.txt (H leak -> 6e23 .. 5e24 yr against SNO+ 9.0e29 yr; X/M floor 2.1e-8, 7.9e-9), sim_floor f1.json,
and two band scans of the candidate gadget made here (w_scan.py, w_scan2.py: free walk only, no seam).

THE TERM.  p-basis (p1, p2); x-movers a = p1 + p2 (+1), b = p1 - p2 (-1).  La = 'a moves one cell, b stays' (lazy shift),
R = exp(+i rho sigma_z) (a coin-type rotation, fixed angle, NOT scaled by the clock).
   G(k) = La(k) R La(-k) R^-1,   G2(k) = G(k) G(-k) = 1 + O(k^2),   G2(pi) = exp(-4 i rho' sigma_z)
   new tick = Sy C Sy C Sx C Sx C G2      (G2 first; it acts along x only; 4 lazy shifts and 4 on-site rotations per tick; unitary, range 1)
   RHO = 0.3 fixed here (band scan: largest doubler gap, 0.475 per tick at th = 0).
 Why x only: a lazy shift along y is not unitary across a seam (L -> L + 1 cells) without a new seam rule.  Consequence registered
 now: with paired shifts and on-site coins the four sublattice copies G, X, Y, M are exactly degenerate (parity theorem:
 (-1)^x anticommutes with every paired shift); the x gadget breaks (-1)^x, so X and M are lifted, H is lifted, but
 Y = (0, pi) is NOT lifted (it stays a copy with the same mass).  Its seam coupling was ~0.048 q^3 (massless), so it is harmless
 but 'all doublers heavy' will NOT be met: registered as a known gap of this design, not to be reported as fixed.

EXPECTATIONS (windows fixed here; rules S-cos-12 and S-cos-16; frequency domain as sim_floor_massive, same rings)
 W1  band: rest energy 4 th exactly (|E(0) - 4 th| <= 1e-12); at th = 0 the G cone is isotropic and c = 2 (|cx/cy - 1| <= 1e-5);
     at th > 0: |cx/cy - 1| <= 1.0 th (Wilson k^2 mass; vanishes for th -> 0); smallest |quasi-energy| for |kx| >= pi/4: >= 0.4 for th <= 0.05.
 W2  no propagating channel outside |kx| < pi/4 at the packet frequency in every run with frequency below the doubler gap:
     sigma_H = sigma_X = 0 identically (n_open_H = n_open_X = 0).  Then the stationary H leak is zero and the nucleon lifetime
     against conversion into H is unbounded by this channel (> 9.0e29 yr).  Runs with frequency above the gap are listed, not hidden.
 W3  same valley: sigma_G / q within 5 % of 0.3077 in every run with q <= 0.0125 (massless and massive); log-slope of sigma_G in u
     over the last 4 points of each speed scan 1 +- 0.05.
     Rival (registered): the flux that used to go into X/M returns into the G valley as a speed-independent floor of order F_X
     (2.1e-8, 7.9e-9); it would show as sigma_G - 0.3077 q -> const > 3e-9 at the smallest q.  Read out as D = sigma_G - (sigma_G/q at rho = 0) q.
 W4  Y valley: sigma_Y within a factor 2 of the rho = 0 value of the same run (stored in g1 / f1) for q <= 0.0125.
 W5  flux balance <= 1e-9 in every run; rho = 0 with the new code reproduces stored sigma_G, sigma_H, sigma_X within 1e-5 relative.
 W6  time domain (new C stepper with the gadget; meshes with one start): rest state after 50 ticks <= 1e-12; norm error <= 1e-12;
     a massive packet through one seam: probability with |k_x| > pi/4 after the passage <= 0.1 x the rho = 0 value of the same packet.
 W7  regressions, 1D along x (the only direction the gadget acts on; kx = 0 motion along y is unchanged identically, G2(0) = 1):
     tick1 = C C Sx C Sx C G2, coin angle m f(x), hop and gadget unslowed.  Each reading at rho = 0 and rho = RHO, same code:
     a) free fall, band derivative a/(g c^2) = f dE/df E''(k)/c^2 at k = 0, m = 0.05, 0.0125: |rho - 0 difference| <= 0.01.
     b) composite (two walkers, contact phase 0.6 once per tick for opposite movers, unslowed): R = a_pair/a_free by band
        derivatives at m = 0.05: |R(RHO) - R(0)| <= 0.01 and |R(RHO) - 1| <= 0.02.
     c) gravimeter phase: two packets of one walker held at heights x1, x2 in f = exp(-g x) for T ticks, relative phase against
        4 m (f(x1) - f(x2)) T: within 1 % at both rho, and |phase(RHO)/phase(0) - 1| <= 0.005.
     d) no signalling: two walkers (product ring, 2 bins each: Bob's marginal over his half), Alice applies / does not apply a local
        unitary to her walker; Bob's position marginal differs by <= 1e-12 with the gadget on (walkers do not interact; the gadget is local).
 W8  lunar drag (formula of g1.txt, post hoc there: da/a = 6 kappa_tr Omega_E (V_E/c)^2 per yr against 1.5e-14): with X/M closed
     kappa_tr = sigma_G_tr(q) + sigma_Y(q) at the nucleon's q = 7.6e-24 -> margin > 1e6 (if W3's rival holds instead: margin from the floor D).
 Verdict rule: 'doubling fixed' only if W2 holds for H AND X/M AND the rival of W3 is rejected; Y is reported as still degenerate.
"""
import os, time
HERE = os.path.dirname(os.path.abspath(__file__))
RHO = 0.3
RULES = ['S-cos-12', 'S-cos-16']
M_MAIN = 4.125
NMAX = 270000
V1 = dict(th=0.1, n=range(11)); V2 = dict(th=0.0125, n=range(8)); T1 = dict(u=0.125, j=range(10))
D_RUN = dict(N=256, th=0.0125, u=(0.1, 0.01, 0.001))
FX = {'S-cos-12': 2.102e-8, 'S-cos-16': 7.881e-9}
if __name__ == '__main__':
    stamp = os.path.join(HERE, 'results', 'prereg_written.txt')
    if not os.path.exists(stamp):
        open(stamp, 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '\n')
    print(open(stamp).read().strip())
