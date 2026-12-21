"""C2 design study: one unitary clock rule for light and matter.  PRE-REGISTRATION.

Written 2026-12-13 before any sim_c2 rule or test code existed (results/thresholds_written.txt: time stamp, md5).
Read beforehand: review_final/REVIEW.md (C2), sim_edge4/item8 (walk.c, eikonal.py, results), checks/report.txt,
checks4/p1c_light_orbits.py + out_p1c.txt, sim_edge4/item5/run_shared.py, sim_quantum/engine.py.  Nothing in those
folders is edited.  Anything added after the first run goes under AMENDMENTS at the bottom with the reason.

Target (continuum limit already tested in checks4/out_p1c.txt):  H = f sqrt(m^2 + f^2 P^2),  f = exp(-GM/(r c^2)).
   rest tick rate  = m f      ("tick ~ f")
   massless speed  = f^2      ("hop  ~ f^2")

Units: one "step" = coin at every cell, then R hops +1 and L hops -1 (the walk of sim_edge4/item8/walk.c).

CANDIDATES
 A  staggered coin ("two-sublattice partial hop").  theta(x) = m f(x) + (-1)^x chi(x),  cos chi = t0 f^2  (t0 = 1 unless
    stated).  Why it could work: the two-step operator has  cos 2w = cos(2 m f) cos^2 k - cos(2 chi) sin^2 k,  so
    w(k=0) = m f exactly and for m = 0  w = cos(chi) |k| = f^2 |k|  near k = 0.  Read as hops: across each link the
    amplitude f_x f_x+1 (= f^2) passes and the rest turns back; the turned-back part cancels on the next link because
    the sign alternates.  Deterministic, no ancilla, 2 amplitudes per cell.  2D form: per tick two x-steps (shift in
    the sigma_x basis) and two y-steps (sigma_y basis), coin = rotation about sigma_z by theta, sign by the parity of
    the coordinate being stepped.
 B  fractional gate, the adopted rule (walk.c mode 0): theta = m f, chi = 0.  Control.  Expected: massless speed 1
    for every f, so no bending and no delay from the rule.
 C  A with cos chi = t0 f ("hop needs one funded cell").  Control.  Expected: half the bending and half the delay.
 D  phase-gradient rule: B plus a phase exp(-i V(x)) on both amplitudes every step, V = 2 k_ref ln f.  Expected:
    bending 4GM/c^2 b only at k = k_ref (scales as k_ref/k) and no delay, because a phase cannot change dx/dt.
 E  three-amplitude lazy walk (left, wait, right) with the one-parameter coin of Stefanak et al. (recalled, not
    looked up), rho = f^2.  Dispersion level only: massless speed against rho, and whether a flat band is present.

PASS CRITERIA (given by the task; the operational definitions are mine and are fixed here)
"""
SEED = 20261213
BEND_TARGET, BEND_TOL = 4.00, 0.01      # deflection x b / (GM/c^2), extrapolated to an infinite path with the exact
                                        # straight-line factor X/sqrt(X^2 + b^2); rays of the rule's own lattice
                                        # dispersion in 2D, f = exp(-a/r), b/a >= 1000, generic oblique direction
SHAPIRO_TARGET, SHAPIRO_TOL = 2.00, 0.01  # one-way delay / [a ln((X+h)/(-X+h))], h = sqrt(X^2+b^2); delay = elapsed
                                        # time minus (path length / vacuum speed of the same lattice at the same k)
                                        # same number from a 1D wave packet through the cut f(x) = exp(-a/sqrt(x^2+b^2))
VG_TOL = 0.01                           # uniform f: wave-packet speed / f^2 and rest phase rate / (m f), each f tested
GRAV_PHASE_TOL = 1e-3                   # |phase_sim / phase_eikonal - 1|, eikonal = rays of the rule's own H(x, k)
                                        # (as sim_edge4 item 8).  Also reported, no pass/fail: phase / (kappa g T^2).
VIS_TOL = 1e-6                          # no decoherence from the clock rule: |1 - V(g)/V(0)| with V the raw fringe
                                        # visibility 2|C|/norm^2 of the same interferometer, clock gradient on / off.
                                        # Diagnostic fixed in advance: V_mm = the same after the two arms are matched
                                        # by one displacement (dx, dk) (maximum of the cross-ambiguity).  If raw fails
                                        # and V_mm passes, the loss is a coherent closure mismatch (velocity-dependent
                                        # force), reported as "raw FAIL, mode-matched PASS", not as a pass.
                                        # The same two numbers are reported for control B.
NORM_TOL = 1e-12                        # |norm^2 - 1| at the end of every wave run of a rule that claims unitarity
NOSIG_TOL = 1e-9                        # Bell pair, Alice's photon in two time bins crosses a slow cell built from the
                                        # rule; Bob's largest shift of P(+) over 0, 22.5, 45 deg against no slow cell.
                                        # sim_quantum Engine unmodified; the slow cell is a new element class here.
                                        # (Zero is a theorem for any unitary on Alice's side: this is a code check.)
# Geometry fixed in advance
RAY = dict(a=1.0, b_over_a=(1e3, 1e4), X_over_a=1e6, k=0.05, heading_deg=27.0)
VG_F = (1.0, 0.999, 0.99, 0.9, 0.7, 0.5)
VG = dict(N=8192, steps=3000, k0=0.15, sigma=150.0, m=0.05)
SHAPIRO_1D = dict(N=16384, a=1.0, b=100.0, X=3000.0, k0=0.2, sigma=120.0)
GRAV = dict(N=16384, T=20000, m=0.2, kappa=0.006, phase_std=2.88, t0=0.95, x_c=9000)   # g = 2.88/(kappa T^2)
BELL = dict(f_slow=(0.9, 0.5), angles_deg=(0.0, 22.5, 45.0))
# A rule PASSES only if every criterion above passes.  Controls B, C, D are expected to fail on light.
# AMENDMENTS (after first run)
# A1 (17:35 UTC, before any 2D test or ray run; found on paper and by the c2lib self-check): the 2D coin sign of
#    rule A must follow the parity of x + y (checkerboard), not of the stepped coordinate alone.  With the latter, the
#    sublattices on which the x and y signs differ have an anisotropic massless speed (self-check at chi = 0.3,
#    k = 0.05: 0.67 to 1.24 of 2 k cos chi by direction; checkerboard: 0.9997 to 0.9999).  The ablation is kept in t1.
# A2 (after the first run of t1): at the registered wavenumbers rule A misses two 1% marks by a lattice (finite k)
#    effect: speed/f^2 = 0.98946 at f = 0.5, k0 = 0.15, and 1D Shapiro factor 2.089 at k0 = 0.2.  The wave runs agree
#    with the rule's own dispersion to 1e-5, which gives v = f^2 [1 - k^2 (1 - f^4)/2 + ...].  The registered numbers
#    stay in the table as FAIL.  Added, post hoc: the same two tests at k0 = 0.1, 0.05, 0.025 (sigma scaled as 30/k0
#    for Shapiro) to show the k^2 law and the k -> 0 value; these are marked "post hoc" wherever quoted.
#    Also changed (reporting only, no criterion): "share left in the L amplitude" is replaced by the share of the norm
#    more than 8 sigma behind the packet centre (backscatter); the L share only measured the local spinor tilt.
#    (same amendment, second edit) Packet centres in T1.4/T1.5 are taken within 8 sigma of the density peak: in the
#    first post hoc run the wide packets (sigma 600) left about 1e-5 of stray norm elsewhere on the ring (wrong-band
#    leakage of the preparation), which moved the plain mean by 0.4% of the lag.  The registered k0 = 0.2 numbers
#    do not change (checked: 2.0890 both ways).
# A3 (after the first run of t3): the registered visibility test cannot resolve 1e-6.  Rule A gives |1 - V_on/V_off| =
#    1.47e-4 and the adopted rule B gives 1.43e-4 in the same geometry; in both the visibility is HIGHER with the
#    gradient on, and mode matching does not remove it.  The fringe loss of 4.5e-4 to 6e-4 is there at g = 0 (the
#    pulses' leakage to the other band, as noted in sim_edge4/thresholds.py), and it moves by 1e-4 with g.  The
#    registered verdict stays: FAIL for A (and for B).  Added, post hoc, a test of the one thing rule A has that
#    could act as a hidden random variable, the sublattice the atom sits on (the order of the +chi and -chi coins):
#    the same gravimeter started one cell over (odd sites, f shifted with it).  Quantity: ensemble visibility loss
#    1 - |C_even + C_odd| / (|C_even| + |C_odd|) and |C_odd/C_even - 1|, compared with 1e-6.  Marked "post hoc".
# A4 (after the first run of t4): the Bell world is run for 15 ticks, not 18.  With 18, the part of Alice's photon that
#    the slow region turns back reached Bob's nearer detector at tick 16 and was counted ('multi'); that is light
#    arriving at light speed, not signalling.  Bob's own detection is at tick 12 in both.  No threshold changed.
# A5 (not registered, exploratory; t5_edges.py): T4 showed that a 4-cell region with sharp edges turns back 58% of a
#    photon at f = 0.9.  Added: reflection off sharp-edged slabs and off cell-to-cell noise in f, for light and for
#    matter at rest, rules A (t0 = 1), A with t0 = 0.8, and B.  No pass mark was set in advance; numbers only.
# A6 (registered at 17:40 UTC, before t6_wave2d.py existed): 2D wave-packet test of rule A, added because T2 is a ray
#    test.  Checkerboard rule on a window that follows the packet; f = exp(-a/sqrt(r^2 + rc^2)).
WAVE2D = dict(a=2.0, b=1000.0, X=2000.0, rc=30.0, k=0.15, sigma_x=24.0, sigma_y=100.0, Lx=256, Ly=2048, ticks=2000)
#    Quantities: deflection = change of <q_y> / <q_x> (means over |psi(q)|^2); lag = x-centre of the f = 1 run minus
#    x-centre of the run with the mass, same number of ticks.  Reference: a bundle of rays of the rule's own dispersion
#    with the packet's initial spread in y, q_y and q_x (Gauss-Hermite weights), run for the same time.
#    PASS: wave/bundle - 1 within 1% for both, and |norm^2 - 1| <= NORM_TOL.  Also reported, no pass mark:
#    centre-ray bending x b/a/(X/h) and lag/(a ln((X+h)/(-X+h))) against 4 and 2 (finite k = 0.15, a/b = 1/500 and
#    the core rc move these by about a percent; T2 carries the registered 4.00 and 2.00 tests).
