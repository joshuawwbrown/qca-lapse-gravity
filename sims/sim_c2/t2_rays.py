"""T2: light bending and Shapiro delay by rays of each rule's own 2D lattice dispersion, f = exp(-a/r).

Phase per tick W(x, q): rules A, C (and B as p = 0):  cos W = cosW2d(qx, qy, c2),  c2 = 2 (f^p)^2 - 1  (c2lib, closed form
checked against the Bloch matrices and the stepping code).  Rule D: W = W_vacuum(q) + 4 k_ref ln f  (two steps of
V = 2 k_ref ln f per unit of light travel; a tick moves light two cells).
Rays: dx/dt = dW/dq, dq/dt = -dW/dx.  Deflection = turn of the group velocity.  Delay = integral of
(1 - |dx/dt| / v_vac(q)) dt in ticks, times v_vac, in cells (the bent path's extra length is excluded, as in checks4 p1c).
"""
import json
import math
import os
import time

import numpy as np
from scipy.integrate import solve_ivp

import thresholds as TH

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
OUT, DATA = [], {}


def say(s=''):
    print(s, flush=True)
    OUT.append(s)


def parts(qx, qy, c2):
    """cos W and its derivatives with respect to qx, qy, c2"""
    Sx, Sy = math.sin(qx)**2, math.sin(qy)**2
    Ax, Ay = 1 - Sx*(1 + c2), 1 - Sy*(1 + c2)
    C = Ax*Ay - Sx*Sy*(1 - c2*c2)
    s2x, s2y = math.sin(2*qx), math.sin(2*qy)
    Cx = -(1 + c2)*s2x*Ay - s2x*Sy*(1 - c2*c2)
    Cy = -(1 + c2)*s2y*Ax - s2y*Sx*(1 - c2*c2)
    Cc = -Sx*Ay - Sy*Ax + 2*c2*Sx*Sy
    return C, Cx, Cy, Cc


def vvac(qx, qy):
    C, Cx, Cy, _ = parts(qx, qy, 1.0)
    s = math.sqrt(1 - C*C)
    return math.hypot(Cx, Cy)/s


def make_rhs(rule, a, kref):
    p = dict(A=2, B=0, C=1, D=0)[rule]

    def rhs(_t, y):
        x, yy, qx, qy = y[:4]
        r = math.hypot(x, yy)
        f = math.exp(-a/r)
        dfx, dfy = f*a*x/r**3, f*a*yy/r**3
        c2 = 2*f**(2*p) - 1 if p else 1.0
        C, Cx, Cy, Cc = parts(qx, qy, c2)
        s = math.sqrt(1 - C*C)
        vx, vy = -Cx/s, -Cy/s
        dWdf = -Cc/s*(4*p*f**(2*p - 1)) if p else 0.0
        if rule == 'D':
            dWdf += 4*kref/f
        sp = math.hypot(vx, vy)
        return [vx, vy, -dWdf*dfx, -dWdf*dfy, 1 - sp/vvac(qx, qy), sp]
    return rhs


def trace(rule, a, b, X, k, heading_deg, kref):
    ang = math.radians(heading_deg)
    qx, qy = k*math.cos(ang), k*math.sin(ang)
    C, Cx, Cy, _ = parts(qx, qy, 1.0)
    g0 = np.array([-Cx, -Cy])
    g0 /= np.linalg.norm(g0)                               # direction of travel in vacuum
    e = np.array([-g0[1], g0[0]])
    start = b*e - X*g0
    rhs = make_rhs(rule, a, kref)
    ev = lambda _t, y: y[0]*g0[0] + y[1]*g0[1] - X
    ev.terminal, ev.direction = True, 1
    sol = solve_ivp(rhs, [0, 3*X], [start[0], start[1], qx, qy, 0.0, 0.0], events=ev, method='DOP853', rtol=1e-12, atol=1e-12)
    y = sol.y[:, -1]
    v = np.array(rhs(0, y)[:2])
    v /= np.linalg.norm(v)
    turn = math.atan2(g0[0]*v[1] - g0[1]*v[0], g0@v)       # > 0: towards +e, i.e. away from the mass at -b e ... sign below
    toward = -turn                                          # the mass sits at the origin, on the -e side of the ray
    delay_cells = y[4]*vvac(qx, qy)
    return toward, delay_cells, sol.t[-1], len(sol.t)


def main():
    t0 = time.time()
    R = TH.RAY
    a, k, hd = R['a'], R['k'], R['heading_deg']
    X = R['X_over_a']*a
    say(f"== T2 rays of each rule's own 2D dispersion, f = exp(-a/r), a = {a} cell, k = {k}, heading {hd} deg, path -X..+X with X = {X:.0e} a ==")
    say(f"   deflection x b / a (after dividing by the straight-line factor X/sqrt(X^2+b^2)); needed {TH.BEND_TARGET} within {TH.BEND_TOL*100:.0f}%")
    say(f"   one-way delay / [a ln((X+h)/(-X+h))]; needed {TH.SHAPIRO_TARGET} within {TH.SHAPIRO_TOL*100:.0f}%")
    DATA['rays'] = {}
    for rule in ('A', 'B', 'C', 'D'):
        rows, ok = [], True
        for boa in R['b_over_a']:
            b = boa*a
            h = math.hypot(X, b)
            defl, dly, tt, n = trace(rule, a, b, X, k, hd, k)
            bend = defl*b/a/(X/h)
            shap = dly/(a*math.log((X + h)/(-X + h)))
            row = dict(b_over_a=boa, bend=bend, shapiro=shap, ticks=tt, ode_steps=n)
            rows.append(row)
            ok &= abs(bend/TH.BEND_TARGET - 1) <= TH.BEND_TOL and abs(shap/TH.SHAPIRO_TARGET - 1) <= TH.SHAPIRO_TOL
            say(f"   {rule}  b/a = {boa:7.0f}: bending {bend:.5f}, Shapiro factor {shap:.5f}   ({n} ODE steps)")
        extra = ''
        if rule in ('A', 'D'):
            # wavelength dependence at b/a = 1000
            b = 1e3*a
            h = math.hypot(X, b)
            vals = []
            for kk in (0.025, 0.1, 0.2):
                defl, dly, _, _ = trace(rule, a, b, X, kk, hd, k)
                vals.append((kk, defl*b/a/(X/h), dly/(a*math.log((X + h)/(-X + h)))))
            extra = '; by k at b/a = 1000: ' + ', '.join(f'k = {kk}: {bb:.4f} / {ss:.4f}' for kk, bb, ss in vals)
            DATA.setdefault('by_k', {})[rule] = vals
            # heading dependence (lattice anisotropy) at b/a = 1000, registered k
            hv = []
            for hh in (0.0, 45.0, 63.0, 152.0):
                defl, dly, _, _ = trace(rule, a, b, X, k, hh, k)
                hv.append((hh, defl*b/a/(X/h), dly/(a*math.log((X + h)/(-X + h)))))
            DATA.setdefault('by_heading', {})[rule] = hv
            extra += '; by heading at k = %g: ' % k + ', '.join(f'{hh:.0f} deg: {bb:.4f} / {ss:.4f}' for hh, bb, ss in hv)
        say(f"   {rule}: {'PASS' if ok else 'FAIL'}{extra}")
        DATA['rays'][rule] = dict(rows=rows, ok=bool(ok))
    DATA['runtime_s'] = time.time() - t0
    say(f"\n(runtime {DATA['runtime_s']:.0f} s)")
    json.dump(DATA, open(os.path.join(RES, 't2.json'), 'w'), indent=1)
    open(os.path.join(RES, 't2.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
