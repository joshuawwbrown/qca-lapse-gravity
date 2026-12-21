"""Item 8 reference: lattice eikonal for the two-amplitude walk.  Independent of the wave code (numpy/scipy only).

One tick of the walk with mixing angle theta has eigenphases exp(-+ i w), cos w = cos(theta) cos(k).  For a slowly
varying theta(x) a packet follows the rays of H(x, k) = arccos(cos theta(x) cos k) and its centre phase advances by
dS = k dx - H dt.  A pulse that flips the internal state multiplies by exp(+-i kappa x): the ray's k jumps by +-kappa
and the phase by +-kappa x(pulse).

Kasevich-Chu sequence (pulses at 0, T, 2T).  Arm A is kicked at T, arm B at 0 and back at T.  The fringe read out as
C = sum_x conj(psi_2) exp(i kappa x) psi_1 has phase
    Phi = Phi_B - Phi_A + kappa xbar + (k_A + k_B)(x_A - x_B)/2        (last term: the arms do not close exactly)
with xbar the mean end position.  Constant pulse phases cancel against the g = 0 run.
"""
import math

import numpy as np
from scipy.integrate import solve_ivp


def make_theta(theta0, g, xc):
    return (lambda x: theta0*(1.0 + g*(x - xc))), theta0*g


def rhs(theta, dtheta):
    def f(_t, y):
        x, k, _S = y
        th = theta(x)
        cw = math.cos(th)*math.cos(k)
        w = math.acos(cw)
        sw = math.sin(w)
        xd = math.cos(th)*math.sin(k)/sw
        kd = -math.sin(th)*math.cos(k)*dtheta/sw
        return [xd, kd, k*xd - w]
    return f


def ray(theta, dtheta, x0, k0, t0, t1, dense=False):
    sol = solve_ivp(rhs(theta, dtheta), (t0, t1), [x0, k0, 0.0], method='DOP853', rtol=1e-13, atol=1e-12, dense_output=dense)
    x, k, S = sol.y[:, -1]
    return (x, k, S, sol.sol) if dense else (x, k, S)


def fringe(theta0, g, xc, x0, kappa, T, k0=0.0, dense=False):
    """Returns Phi (rad), the end mismatch (dx, dk) and, if dense, a function t -> separation x_B - x_A."""
    theta, dth = make_theta(theta0, g, xc)
    a1 = ray(theta, dth, x0, k0, 0.0, T, dense)
    a2 = ray(theta, dth, a1[0], a1[1] + kappa, T, 2*T, dense)
    b1 = ray(theta, dth, x0, k0 + kappa, 0.0, T, dense)
    b2 = ray(theta, dth, b1[0], b1[1] - kappa, T, 2*T, dense)
    phiA = a1[2] + kappa*a1[0] + a2[2]
    phiB = kappa*x0 + b1[2] - kappa*b1[0] + b2[2]
    xA, kA, xB, kB = a2[0], a2[1], b2[0], b2[1] + kappa          # both read in internal state 2
    xbar = 0.5*(xA + xB)
    phi = phiB - phiA + kappa*xbar + 0.5*(kA + (kB - kappa))*(xA - xB)
    out = dict(phi=phi, dx=xB - xA, dk=kB - kA, xA=xA, xB=xB, fall=0.5*(xA + xB) - x0)
    if dense:
        def sep(t):
            t = np.asarray(t, float)
            first = t <= T
            xa = np.where(first, a1[3](np.minimum(t, T))[0], a2[3](np.maximum(t, T))[0])
            xb = np.where(first, b1[3](np.minimum(t, T))[0], b2[3](np.maximum(t, T))[0])
            return xb - xa

        def pos(t):
            t = np.asarray(t, float)
            first = t <= T
            xa = np.where(first, a1[3](np.minimum(t, T))[0], a2[3](np.maximum(t, T))[0])
            xb = np.where(first, b1[3](np.minimum(t, T))[0], b2[3](np.maximum(t, T))[0])
            return xa, xb
        out['sep'], out['pos'] = sep, pos
    return out


def gravity_phase(theta0, g, xc, x0, kappa, T):
    """Phi(g) - Phi(0), and the ray data of the g run."""
    a = fringe(theta0, g, xc, x0, kappa, T)
    b = fringe(theta0, 0.0, xc, x0, kappa, T)
    return a['phi'] - b['phi'], a
