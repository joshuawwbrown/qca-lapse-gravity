"""Lattice eikonal of the staggered-coin family (rules A, B, C) for the Kasevich-Chu sequence.  Same construction as
sim_edge4/item8/eikonal.py (rays of H(x, k), action k dx - H dt, pulse phases kappa x), with
    H = (1/2) arccos(u),  u = cos(2 m f) cos^2 k - c2 sin^2 k,  c2 = 2 (t0 f^p)^2 - 1,  f = 1 + g (x - xc).
Written without the wave code (numpy/scipy only)."""
import math

from scipy.integrate import solve_ivp


def rhs(m, g, xc, t0, p):
    def fn(_t, y):
        x, k, _S = y
        f = 1.0 + g*(x - xc)
        c2 = 2*(t0*f**p)**2 - 1
        ck, sk = math.cos(k), math.sin(k)
        u = math.cos(2*m*f)*ck*ck - c2*sk*sk
        H = 0.5*math.acos(u)
        rt = math.sqrt(1 - u*u)
        uk = -(math.cos(2*m*f) + c2)*math.sin(2*k)
        ux = (-2*m*math.sin(2*m*f)*ck*ck - (4*p*t0*t0*f**(2*p - 1) if p else 0.0)*sk*sk)*g
        xd = -0.5*uk/rt
        kd = 0.5*ux/rt
        return [xd, kd, k*xd - H]
    return fn


def ray(fn, x0, k0, t0, t1):
    sol = solve_ivp(fn, (t0, t1), [x0, k0, 0.0], method='DOP853', rtol=1e-13, atol=1e-12)
    return sol.y[:, -1]


def fringe(m, g, xc, t0, p, x0, kappa, T, k0=0.0):
    fn = rhs(m, g, xc, t0, p)
    a1 = ray(fn, x0, k0, 0.0, T)
    a2 = ray(fn, a1[0], a1[1] + kappa, T, 2*T)
    b1 = ray(fn, x0, k0 + kappa, 0.0, T)
    b2 = ray(fn, b1[0], b1[1] - kappa, T, 2*T)
    phiA = a1[2] + kappa*a1[0] + a2[2]
    phiB = kappa*x0 + b1[2] - kappa*b1[0] + b2[2]
    xA, kA, xB, kB = a2[0], a2[1], b2[0], b2[1] + kappa
    xbar = 0.5*(xA + xB)
    phi = phiB - phiA + kappa*xbar + 0.5*(kA + (kB - kappa))*(xA - xB)
    return dict(phi=phi, dx=xB - xA, dk=kB - kA, xA=xA, xB=xB, fall=xbar - x0, sep=b1[0] - a1[0])


def gravity_phase(m, g, xc, t0, p, x0, kappa, T):
    a = fringe(m, g, xc, t0, p, x0, kappa, T)
    b = fringe(m, 0.0, xc, t0, p, x0, kappa, T)
    return a['phi'] - b['phi'], a, b
