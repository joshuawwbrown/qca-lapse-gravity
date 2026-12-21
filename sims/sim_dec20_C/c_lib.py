"""Band tools for the tick with both bond-swap gadgets (placement B):  U(kx, ky) = Sy C Sy C G2y  Sx C Sx C G2x.
Vectorised 2x2 algebra in the p basis; U = u0 - i (u . sigma), E = atan2(|u|, u0) in [0, pi] (accurate at small E, unlike arccos of the trace).
Sign convention of the mesh code (y_mesh.operators, y_runs.spinor): the physical tick is y_gadget.tick(kx, ky, th, -rho, -rho, 'B')."""
import math
import numpy as np


def _mul(A, B):
    return (A[0]*B[0] + A[1]*B[2], A[0]*B[1] + A[1]*B[3], A[2]*B[0] + A[3]*B[2], A[2]*B[1] + A[3]*B[3])


def _rot(ax, ang):
    """exp(-i ang sigma_ax) as (m11, m12, m21, m22); ang may be an array"""
    c, s = np.cos(ang) + 0j, np.sin(ang) + 0j
    if ax == 'x':
        return (c, -1j*s, -1j*s, c)
    if ax == 'y':
        return (c, -s, s, c)
    return (c - 1j*s, 0*c, 0*c, c + 1j*s)


def _G2(k, rho, ax):
    """g(k) g(-k), g(k) = La(k) R La(-k) R^-1, La(k) = e^{-ik/2} rot(ax, k/2), R = rot(z, rho)   (y_gadget.G2)"""
    def g(kk):
        La, Lb = _rot(ax, kk/2), _rot(ax, -kk/2)            # the two phases e^{-ik/2} e^{+ik/2} cancel
        return _mul(_mul(La, _rot('z', rho + 0*kk)), _mul(Lb, _rot('z', -rho + 0*kk)))
    return _mul(g(k), g(-k))


def tick(kx, ky, th, rx, ry):
    """physical tick (mesh sign convention), arrays broadcast; returns (m11, m12, m21, m22)"""
    kx, ky, th = np.broadcast_arrays(np.asarray(kx, float), np.asarray(ky, float), np.asarray(th, float))
    C = _rot('z', th)
    X = _mul(_mul(_rot('x', kx), C), _mul(_rot('x', kx), C))
    Y = _mul(_mul(_rot('y', ky), C), _mul(_rot('y', ky), C))
    if rx != 0.0:
        X = _mul(X, _G2(kx, -rx, 'x'))
    if ry != 0.0:
        Y = _mul(Y, _G2(ky, -ry, 'y'))
    return _mul(Y, X)


def energy(kx, ky, th, rx, ry):
    m11, m12, m21, m22 = tick(kx, ky, th, rx, ry)
    u0 = 0.5*(m11 + m22).real
    uz, ux, uy = 0.5*(m11 - m22).imag, 0.5*(m12 + m21).imag, 0.5*(m12 - m21).real
    return np.arctan2(np.sqrt(ux*ux + uy*uy + uz*uz), u0)


def spinor(kx, ky, th, rx, ry):
    """positive-energy Bloch spinor (p1, p2) (eigenvalue exp(-iE)) and E; arrays"""
    m11, m12, m21, m22 = tick(kx, ky, th, rx, ry)
    E = energy(kx, ky, th, rx, ry)
    lam = np.exp(-1j*E)
    # eigenvector of [[m11, m12], [m21, m22]]: (m12, lam - m11) or (lam - m22, m21); take the better conditioned one
    a1, b1 = m12, lam - m11
    a2, b2 = lam - m22, m21
    use2 = (np.abs(a2)**2 + np.abs(b2)**2) > (np.abs(a1)**2 + np.abs(b1)**2)
    a, b = np.where(use2, a2, a1), np.where(use2, b2, b1)
    n = np.sqrt(np.abs(a)**2 + np.abs(b)**2)
    n = np.where(n > 0, n, 1.0)
    ph = np.exp(-1j*np.angle(np.where(np.abs(a) > 1e-300, a, 1.0)))
    return a/n*ph, b/n*ph, E


def ceff2(th, rx, ry, phi=0.0):
    """E0 E''(0) along the direction phi: limit of (E^2 - E0^2) / k^2 (Richardson in k^2)"""
    e0 = energy(0.0, 0.0, th, rx, ry)
    h = 0.05*max(float(th), 1e-3)
    c, s = math.cos(phi), math.sin(phi)
    d1 = (energy(h*c, h*s, th, rx, ry)**2 - e0**2)/h**2
    d2 = (energy(2*h*c, 2*h*s, th, rx, ry)**2 - e0**2)/(2*h)**2
    return float((4*d1 - d2)/3)


def fall_factor(th, rx, ry, phi=0.0):
    """a / (g c^2) for a walker at rest, c = 2: (th dE0/dth / E0) x E0 E'' / 4"""
    d = 1e-4
    e0 = float(energy(0.0, 0.0, th, rx, ry))
    w = float(energy(0.0, 0.0, th*(1 + d), rx, ry) - energy(0.0, 0.0, th*(1 - d), rx, ry))/(2*d)
    return w/e0*ceff2(th, rx, ry, phi)/4
