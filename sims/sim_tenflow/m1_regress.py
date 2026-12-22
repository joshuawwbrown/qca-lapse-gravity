"""M1 (regression only, plan V2 item 1): the 1D graded mesh is the coin world relabelled.
 (a) composite fall ratio R on the mesh = R of the coin world (sim_composite/l_pair.py imported read-only);
 (b) 1D mesh waves: Shapiro delay of light, lag of a massive packet against the ray of H = sqrt(m^2 f^2 + f^4 k^2), redshift;
 (c) rays of the mesh world around a point mass: light bending, perihelion advance; the same without the extra cells."""
import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

import m_thresholds as TH
from m_common import Report

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_composite'))
import l_pair as P                                                             # noqa: E402  (read-only import)

R = Report('m1')
say = R.say

# ------------------------------------------------------------------ (a) composite fall ratio
say("== M1a composite fall ratio: coin world (stored) and the same pair on the 1D mesh (cell momentum = f^2 x coordinate momentum) ==")
m, phi, f0, MB, dl = 0.1, 0.6, math.exp(-0.02), 256, 1e-3
h = 0.05*m


def fall(mesh):
    kf = (lambda f: f*f) if mesh else (lambda f: 1.0)                         # cell momentum per unit coordinate momentum
    p = P.Pair(lambda K, ff, ph: P.W_even(m, ff, 'coin', K*kf(ff), ph, 'opp', MB), 2, P.score_even(MB), f0, phi, m, 2*m*f0)
    hk = h/kf(f0)                                                              # same cell-momentum steps in both worlds
    E0, E1, E2 = p.E0, p.E(hk), p.E(2*hk)
    Epp = (16*(E1 - E0) - (E2 - E0))/(6*hk*hk)
    wt = (p.E(f=f0*math.exp(dl)) - p.E(f=f0*math.exp(-dl)))/(2*dl)
    fE = lambda k, f: P.free_E(k*kf(f), f, m, 'coin')
    F0, F1, F2 = fE(0.0, f0), fE(hk, f0), fE(2*hk, f0)
    Fpp = (16*(F1 - F0) - (F2 - F0))/(6*hk*hk)
    fwt = (fE(0.0, f0*math.exp(dl)) - fE(0.0, f0*math.exp(-dl)))/(2*dl)
    return wt*Epp/(fwt*Fpp), E0, wt, Epp


Rc, E0c, wc, Ec = fall(False)
Rm, E0m, wm, Em = fall(True)
say(f"   coin world: E_b/2mf = {E0c/(2*m*f0):.6f}, R = {Rc:.6f}  (stored {TH.M1_R_STORED}; |diff| {abs(Rc - TH.M1_R_STORED):.1e} <= {TH.M1_R_TOL}): {R.check('M1 R coin world = stored', abs(Rc - TH.M1_R_STORED) <= TH.M1_R_TOL)}")
say(f"   mesh world: R = {Rm:.6f};  curvature in coordinate momentum / f0^4 x cell curvature = {Em/(f0**4*Ec):.12f};  |R_mesh - R_coin| = {abs(Rm - Rc):.1e} (<= {TH.M1_R_IDENTITY}): "
    f"{R.check('M1 R mesh = R coin (identity)', abs(Rm - Rc) <= TH.M1_R_IDENTITY, 'mine')}")
R.data['R'] = dict(coin=Rc, mesh=Rm)

# ------------------------------------------------------------------ (b) 1D mesh waves


from m1_regress_lib import make_mesh, packet, walk                             # noqa: E402

say("\n== M1b 1D graded mesh (cells per coordinate length exp(2U), coin angle m exp(-U)), U = U0 / (1 + ((x - 1000)/30)^2), U0 = 0.004 ==")
X, U0, w = 2000, 0.004, 30.0
Ub = lambda x: U0/(1 + ((x - 1000.0)/w)**2)
xa, xb = 500.0, 1500.0
intU = U0*w*(math.atan((xb - 1000)/w) - math.atan((xa - 1000)/w))
xc, th, ntot = make_mesh(Ub, X, 0.0)
ia, ib = int(np.searchsorted(xc, xa)), int(np.searchsorted(xc, xb))
psi = packet(len(xc), ia, 12.0, 0.4, 0.0)
T = ib - ia
out = walk(psi, np.zeros(len(xc)), T)
cen = float((np.abs(out)**2).sum(0) @ np.arange(len(xc)))
idx = lambda x: float(np.interp(x, xc, np.arange(len(xc))))                 # cell index as a function of the coordinate
delay = (idx(xb) - idx(xa)) - (xb - xa)
say(f"   light (coin angle 0): packet moved {cen - ia:+.6f} cells in {T} ticks (one cell per tick); cells between x = {xa:g} and {xb:g}: {idx(xb) - idx(xa):.4f}")
shap = delay/intU
say(f"   Shapiro delay {delay:.4f} ticks; integral of U = {intU:.4f}; delay / integral = {shap:.4f} (2.00 within {TH.M1_SHAPIRO:.0%}): {R.check('M1 Shapiro 2.00', abs(shap/2 - 1) <= TH.M1_SHAPIRO)}")
# massive packet
# CORRECTED after the first run: sigma 24 has a momentum spread of 42% and the lag depends on 1/v - 3v, so the centroid is not the
# central ray; now sigma 150 (spread 7%) on a ring of 4000 with the same bump at its middle.
mm, kk, sg, Tm, X2 = 0.1, 0.05, 150.0, 3100, 4000
Ub2 = lambda x: U0/(1 + ((x - 2000.0)/w)**2)
xa = 1300.0
xc, th, ntot = make_mesh(Ub2, X2, mm)
xf, thf, _ = make_mesh(lambda x: 0*x, X2, mm)
cens = []
for xcell, thc in ((xc, th), (xf, thf)):
    i0 = int(np.searchsorted(xcell, xa))
    o = walk(packet(len(xcell), i0, sg, kk, mm), thc, Tm)
    cens.append((float((np.abs(o)**2).sum(0) @ xcell), xcell[i0]))
lag_wave = (cens[1][0] - cens[1][1]) - (cens[0][0] - cens[0][1])


def ray1d(Ufun, dU, x0, k0, T, m):
    def rhs(_t, y):
        x, k = y
        f = math.exp(-Ufun(x))
        H = math.sqrt(m*m*f*f + f**4*k*k)
        dfdx = -f*dU(x)
        return [f**4*k/H, -(m*m*f + 2*f**3*k*k)*dfdx/H]
    return solve_ivp(rhs, (0, T), [x0, k0], method='DOP853', rtol=1e-12, atol=1e-12).y[0, -1]


dUb = lambda x: -U0*2*(x - 2000.0)/w**2/(1 + ((x - 2000.0)/w)**2)**2
lag_ray = ray1d(lambda x: 0.0, lambda x: 0.0, xa, kk, Tm, mm) - ray1d(Ub2, dUb, xa, kk, Tm, mm)
v0 = kk/math.hypot(mm, kk)
say(f"   massive packet (m {mm}, k {kk}, v = {v0:.3f} c, sigma {sg:g}, {Tm} ticks): centroid lag behind the flat mesh {lag_wave:+.4f} coordinate cells; ray of H = sqrt(m^2 f^2 + f^4 k^2): {lag_ray:+.4f}; "
    f"ratio {lag_wave/lag_ray:.4f} (1 within {TH.M1_MASSIVE_LAG:.0%}): {R.check('M1 massive lag = ray', abs(lag_wave/lag_ray - 1) <= TH.M1_MASSIVE_LAG, 'mine')}")
red = float(np.max(np.abs(th/mm - np.exp(-Ub2(xc)))))
say(f"   redshift: rest phase per tick / m = exp(-U) at every cell, largest deviation {red:.1e} (<= {TH.M1_REDSHIFT}): {R.check('M1 redshift', red <= TH.M1_REDSHIFT)}  (the clock rule itself; nothing new on the mesh)")
R.data['wave1d'] = dict(shapiro=shap, lag_wave=lag_wave, lag_ray=lag_ray)

# ------------------------------------------------------------------ (c) rays around a point mass
say("\n== M1c rays around a point mass, f = exp(-GM/r): mesh world H = sqrt(m^2 f^2 + f^4 k^2); clock only H = f sqrt(m^2 + k^2) ==")


def rhs2d(m, mesh):
    def fn(_t, y):
        x, yy, kx, ky = y
        r = math.hypot(x, yy)
        f = math.exp(-1.0/r)
        k2 = kx*kx + ky*ky
        if mesh:
            H = math.sqrt(m*m*f*f + f**4*k2)
            vx, vy, dHdf = f**4*kx/H, f**4*ky/H, (m*m*f + 2*f**3*k2)/H
        else:
            H = f*math.sqrt(m*m + k2)
            vx, vy, dHdf = f*f*kx/H, f*f*ky/H, H/f
        dfr = f/(r*r)                                                          # df/dr
        return [vx, vy, -dHdf*dfr*x/r, -dHdf*dfr*yy/r]
    return fn


res = {}
for mesh in (True, False):
    b, X0 = 1e4, 1e7
    fn = rhs2d(0.0, mesh)
    sol = solve_ivp(fn, (0, 2.2*X0), [-X0, b, 1.0, 0.0], method='DOP853', rtol=1e-13, atol=1e-13)
    y = sol.y[:, -1]
    v = fn(0, y)
    bend = -math.atan2(v[1], v[0])*b
    # perihelion: bound orbit, p ~ 5000 GM, e ~ 0.2
    fn = rhs2d(1.0, mesh)
    rp = 5000.0/1.2
    vp = math.sqrt(1.2/rp)
    ev = lambda _t, y: y[0]*fn(0, y)[0] + y[1]*fn(0, y)[1]
    ev.direction = 1
    sol = solve_ivp(fn, (0, 3.2*2*math.pi*(5000/0.96)**1.5), [rp, 0.0, 0.0, vp/math.sqrt(1 - vp*vp)], method='DOP853', rtol=1e-13, atol=1e-13, events=ev, dense_output=True)
    ang = np.unwrap([math.atan2(e[1], e[0]) for e in sol.y_events[0]])
    rmin = float(np.mean([math.hypot(e[0], e[1]) for e in sol.y_events[0]]))
    ev2 = lambda _t, y: ev(_t, y)
    ev2.direction = -1
    sol2 = solve_ivp(fn, (0, 1.2*2*math.pi*(5000/0.96)**1.5), [rp, 0.0, 0.0, vp/math.sqrt(1 - vp*vp)], method='DOP853', rtol=1e-13, atol=1e-13, events=ev2)
    rmax = float(math.hypot(sol2.y_events[0][0][0], sol2.y_events[0][0][1]))
    p_eff = 2*rmin*rmax/(rmin + rmax)
    adv = float(np.mean(np.diff(ang)))                                         # unwrapped perihelion angles differ by the advance alone (first run subtracted 2 pi again)
    res[mesh] = dict(bend=bend, peri=adv*p_eff/(6*math.pi), p=p_eff, e=(rmax - rmin)/(rmax + rmin), orbits=len(ang) - 1)
r = res[True]
say(f"   mesh world:  light bending x b / GM = {r['bend']:.4f} (4.00 within {TH.M1_BEND:.0%}): {R.check('M1 bending 4.00', abs(r['bend']/4 - 1) <= TH.M1_BEND)};  "
    f"perihelion advance / (6 pi GM / p) = {r['peri']:.4f} over {r['orbits']} orbits, p = {r['p']:.0f} GM, e = {r['e']:.3f} (1.00 within {TH.M1_PERI:.0%}): {R.check('M1 perihelion 1.00', abs(r['peri'] - 1) <= TH.M1_PERI)}")
r = res[False]
say(f"   clock only:  light bending x b / GM = {r['bend']:.4f} (2.00): {R.check('M1 clock-only bending 2.00', abs(r['bend']/TH.M1_CLOCK_ONLY[0] - 1) <= 0.01, 'mine')};  "
    f"perihelion advance / (6 pi GM / p) = {r['peri']:.4f} (1/3): {R.check('M1 clock-only perihelion 1/3', abs(r['peri']/TH.M1_CLOCK_ONLY[1] - 1) <= 0.01, 'mine')}")
say("   (rays of the continuum dispersion; the lattice test of the bending is M2's heading against the cell count)")
R.data['rays'] = {('mesh' if k else 'clock_only'): v for k, v in res.items()}
R.close()
