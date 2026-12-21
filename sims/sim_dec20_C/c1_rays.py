"""C1-R rays around a point mass (sim_tenflow/m1_regress.py part c, copied) with the gadget's term in the dispersion:
H = sqrt(m^2 f^2 + f^4 k^2 (1 + eps f)), f = exp(-GM/r), eps = 0.557 th for a massive walker (band, C1-B), 0 for light."""
import math
import numpy as np
from scipy.integrate import solve_ivp
import c_thresholds as TH
from c_common import Report

R = Report('c1_rays')
say = R.say


def rhs2d(m, eps):
    def fn(_t, y):
        x, yy, kx, ky = y
        r = math.hypot(x, yy)
        f = math.exp(-1.0/r)
        k2 = kx*kx + ky*ky
        H = math.sqrt(m*m*f*f + f**4*k2*(1 + eps*f))
        vx, vy = f**4*(1 + eps*f)*kx/H, f**4*(1 + eps*f)*ky/H
        dHdf = (m*m*f + 2*f**3*k2 + 2.5*eps*f**4*k2)/H
        dfr = f/(r*r)
        return [vx, vy, -dHdf*dfr*x/r, -dHdf*dfr*yy/r]
    return fn


say('== C1-R rays, f = exp(-GM/r), H = sqrt(m^2 f^2 + f^4 k^2 (1 + eps f)) ==')
b, X0 = 1e4, 1e7
fn = rhs2d(0.0, 0.0)
sol = solve_ivp(fn, (0, 2.2*X0), [-X0, b, 1.0, 0.0], method='DOP853', rtol=1e-13, atol=1e-13)
v = fn(0, sol.y[:, -1])
bend = -math.atan2(v[1], v[0])*b
say(f"   light (m = 0, eps = 0: the tick's light cone is unchanged at k -> 0): bending x b / GM = {bend:.4f} (stored {TH.R_BEND[0]} within {TH.R_BEND[1]}): {R.check('R bending unchanged', abs(bend - TH.R_BEND[0]) <= TH.R_BEND[1])}")
res = {}
for eps in TH.R_EPS:
    fn = rhs2d(1.0, eps)
    rp = 5000.0/1.2
    vp = math.sqrt(1.2/rp)
    ev = lambda _t, y, fn=fn: y[0]*fn(0, y)[0] + y[1]*fn(0, y)[1]
    ev.direction = 1
    y0 = [rp, 0.0, 0.0, vp/math.sqrt(1 - vp*vp)]
    sol = solve_ivp(fn, (0, 3.2*2*math.pi*(5000/0.96)**1.5), y0, method='DOP853', rtol=1e-13, atol=1e-13, events=ev)
    ang = np.unwrap([math.atan2(e[1], e[0]) for e in sol.y_events[0]])
    rmin = float(np.mean([math.hypot(e[0], e[1]) for e in sol.y_events[0]]))
    ev2 = lambda _t, y, ev=ev: ev(_t, y)
    ev2.direction = -1
    sol2 = solve_ivp(fn, (0, 1.2*2*math.pi*(5000/0.96)**1.5), y0, method='DOP853', rtol=1e-13, atol=1e-13, events=ev2)
    rmax = float(math.hypot(sol2.y_events[0][0][0], sol2.y_events[0][0][1]))
    p_eff = 2*rmin*rmax/(rmin + rmax)
    adv = float(np.mean(np.diff(ang)))
    res[eps] = dict(peri=adv*p_eff/(6*math.pi), p=p_eff, e=(rmax - rmin)/(rmax + rmin), orbits=len(ang) - 1)
    say(f"   massive, eps = {eps:<6g}: perihelion advance / (6 pi GM / p) = {res[eps]['peri']:.5f} over {res[eps]['orbits']} orbits (p = {p_eff:.0f} GM, e = {res[eps]['e']:.3f})")
p0 = res[0.0]['peri']
say(f"   eps = 0: {p0:.4f} (stored {TH.R_PERI0[0]} within {TH.R_PERI0[1]}): {R.check('R perihelion at eps = 0', abs(p0 - TH.R_PERI0[0]) <= TH.R_PERI0[1])}")
sl = [(res[e]['peri'] - p0)/e for e in TH.R_EPS if e > 0]
say(f"   shift per eps: {', '.join(f'{s:+.4f}' for s in sl)} (registered {TH.R_PERI_SLOPE[0]:.3f} +- {TH.R_PERI_SLOPE[1]}): {R.check('R perihelion shift = eps / 3', all(abs(s - TH.R_PERI_SLOPE[0]) <= TH.R_PERI_SLOPE[1] for s in sl), 'mine')}")
say(f"   scale: eps = 0.557 th; a nucleon at the Planck tick has th = 1.9e-20, so the shift of the perihelion ratio is ~{sl[0]*0.557*1.9e-20:.0e}; at the cell bound 8e-28 m ~{sl[0]*0.557*9.5e-13:.0e}.")
say("   Shapiro delay of light: geometry of the graded mesh (cell count), measured in c1_walk (1D mesh) with the gadget on.")
R.data['bend'], R.data['peri'] = bend, {str(k): v for k, v in res.items()}
R.data['slope'] = sl
R.close()
