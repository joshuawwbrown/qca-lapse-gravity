"""K3: light and perihelion with the packet-carried U (continuum limit of the hop rules, as sim_sm/t2_flow.py 2.4; the U
profile is the a/r the flow run gives, accumulated along the path from the signed link current).  Three tilt weights
for light plus one extra, and the perihelion rerun.  Writes results/k3.txt, k3.json."""
import math

import numpy as np
from scipy.integrate import solve_ivp

import k_thresholds as TH
from k_common import Report

R = Report('k3')
say = R.say
# variant: (hop speed as a function of f, momentum gain per unit time / (|P| grad U) as a function of f)
RULES = {'unslowed, weight E': (lambda f: 1.0, lambda f: 1.0),
         'unslowed, weight 2E': (lambda f: 1.0, lambda f: 2.0),
         'rule A (hop f^2)': (lambda f: f*f, lambda f: 2*f*f),
         'clock on rotation only (hop f)': (lambda f: f, lambda f: f)}


def photon(b, X, speed, weight, a=1.0):
    d0 = np.array([1.0, 0.3, 0.2])
    d0 /= np.linalg.norm(d0)
    e = np.cross(d0, [0, 0, 1.0])
    e /= np.linalg.norm(e)
    e = math.cos(0.7)*e + math.sin(0.7)*np.cross(d0, e)
    x0 = b*e - X*d0

    def rhs(t, y):
        x, P, U = y[:3], y[3:6], y[7]
        r = np.linalg.norm(x)
        gU = -a*x/r**3
        f = math.exp(-U)
        Pn = np.linalg.norm(P)
        v = speed(f)*P/Pn
        return np.concatenate([v, weight(f)*Pn*gU, [speed(f)], [gU@v]])    # y[6] = path length, y[7] = carried U (signed current along the hop)
    ev = lambda t, y: y[:3]@d0 - X
    ev.terminal, ev.direction = True, 1
    s = solve_ivp(rhs, [0, 5*X], np.concatenate([x0, d0, [0.0], [a/np.linalg.norm(x0)]]), events=ev, rtol=1e-12, atol=1e-12, method='DOP853')
    P = s.y[3:6, -1]
    ang = math.acos(min(1.0, P@d0/np.linalg.norm(P)))
    return ang*b/a, (s.t[-1] - s.y[6, -1])/(a*math.log(4*X*X/b/b)), abs(s.y[7, -1] - a/np.linalg.norm(s.y[:3, -1]))


def perihelion(a=1.0, rp=3000.0, ecc=0.3):
    """test body, H = f sqrt(m^2 + f^2 P^2), f = exp(-U) with U carried; advance per orbit / (6 pi a / p)"""
    vp = math.sqrt(a*(1 + ecc)/rp)
    x0, P0 = np.array([rp, 0.0]), np.array([0.0, vp/math.sqrt(1 - vp*vp)])

    def rhs(t, y):
        x, P, U = y[:2], y[2:4], y[4]
        r = np.linalg.norm(x)
        gU = -a*x/r**3
        f = math.exp(-U)
        en = math.sqrt(1 + f*f*(P@P))
        v = f**3*P/en
        return np.concatenate([v, f*(en + f*f*(P@P)/en)*gU, [gU@v]])     # momentum gain: once the rest rotation, twice the hop rotation
    ev = lambda t, y: y[:2]@y[2:4]
    ev.direction = 1
    period = 2*math.pi*math.sqrt((rp/(1 - ecc))**3/a)
    s = solve_ivp(rhs, [0, 2.3*period], np.concatenate([x0, P0, [a/rp]]), events=ev, rtol=1e-12, atol=1e-12, method='DOP853', dense_output=True)
    te = [t for t in s.t_events[0] if t > 0.5*period]
    ang = [math.atan2(*s.sol(t)[:2][::-1]) for t in te]
    tt = np.linspace(0, period, 20001)
    rr = np.linalg.norm(s.sol(tt)[:2], axis=0)
    p_semi = 2*rr.min()*rr.max()/(rr.min() + rr.max())
    return ang[0]/(6*math.pi*a/p_semi), (ang[1] - ang[0])/(6*math.pi*a/p_semi) if len(ang) > 1 else float('nan')


say("== K3 light: deflection x b / a and one-way delay / [a ln(4 X^2 / b^2)], X = 1e6 a (delay = elapsed time minus path length) ==")
out = {}
for name, (speed, weight) in RULES.items():
    rows = []
    for b in (150.0, 1e3, 1e4):
        bend, shap, dU = photon(b, 1e6, speed, weight)
        rows.append(dict(b=b, bend=bend, shapiro=shap, carried_error=dU))
    out[name] = rows
    r1 = rows[1]
    eb, es = TH.K3_RAYS[name]
    who = 'mine' if name.startswith('clock on') else 'plan'
    okb = abs(r1['bend']/eb - 1) <= TH.K3_TOL
    oks = abs(r1['shapiro']) <= TH.K3_ZERO if es == 0 else abs(r1['shapiro']/es - 1) <= TH.K3_TOL
    say(f"   {name:32s} b = 150: {rows[0]['bend']:.4f} / {rows[0]['shapiro']:.4f};  b = 1000: {r1['bend']:.4f} / {r1['shapiro']:.4f};  b = 1e4: {rows[2]['bend']:.4f} / {rows[2]['shapiro']:.4f}"
        f"   registered {eb:.2f} / {es:.2f} at b = 1000 [{who}]: bending {R.check('K3 bending, ' + name, okb, who)}, delay {R.check('K3 delay, ' + name, oks, who)}")
say(f"   largest |carried U - a/r| at the end of a ray: {max(r['carried_error'] for rows in out.values() for r in rows):.1e}")
say("   -> a steering tilt with unslowed hops bends light (2 or 4, by the weight chosen) but gives no Shapiro delay at any weight; both numbers come out")
say("      together only when the hop itself is slowed by f^2 (rule A), and then the 'weight 2E' is not a choice: it is the gradient of that same hop rate")
p1, p2 = perihelion()
say(f"\n   perihelion advance / (6 pi a / p), r_p = 3000 a, e = 0.3, H = f sqrt(m^2 + f^2 P^2): first orbit {p1:.4f}, second {p2:.4f} (plan 1.001 +- 0.001; rerun of the stored 1.0010): "
    f"{R.check('K3 perihelion', abs(p1 - TH.K3_PERIHELION[0]) <= TH.K3_PERIHELION[1])}")
R.data.update(rays=out, perihelion=[p1, p2])
R.close()
