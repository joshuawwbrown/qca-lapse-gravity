"""sim_wilson: sim_floor_massive/g_lib.py (imported read-only) with the per-row transfer matrix W(k) replaced by W(k) G2(k).
Everything after the x part (the two y substeps, the seam matrix, the solver, the readings) is g_lib's, unchanged: the Bloch
relation there holds for any SU(2) W.  RHO = 0 gives g_lib back."""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'sim_floor_massive'))
sys.path.insert(0, os.path.join(HERE, '..', 'sim_floor'))
import g_lib as G
RHO = [0.0]
_W_old = G.Wmat


def G2_p(k, rho):
    """gadget in the p basis, vectorised: arrays g11, g12, g21, g22.  R = exp(+i rho sz) = diag(e^{i rho}, e^{-i rho})"""
    k = np.asarray(k, float)
    def La(kk):                                   # e^{-ik/2} (cos k/2 - i sin k/2 sx)
        ph, c, s = np.exp(-0.5j*kk), np.cos(kk/2), np.sin(kk/2)
        return ph*c, -1j*ph*s, -1j*ph*s, ph*c
    def mul(A, B):
        return (A[0]*B[0] + A[1]*B[2], A[0]*B[1] + A[1]*B[3], A[2]*B[0] + A[3]*B[2], A[2]*B[1] + A[3]*B[3])
    one = np.ones_like(k, dtype=complex)
    R = (np.exp(1j*rho)*one, 0*one, 0*one, np.exp(-1j*rho)*one)
    Ri = (np.exp(-1j*rho)*one, 0*one, 0*one, np.exp(1j*rho)*one)
    g = lambda kk: mul(mul(La(kk), R), mul(La(-kk), Ri))
    return mul(g(k), g(-k))


def Wmat(k, th):
    W = _W_old(k, th)                              # in the y basis (a, b) = (p1 - i p2, p1 + i p2)
    if RHO[0] == 0.0:
        return W
    g11, g12, g21, g22 = G2_p(k, RHO[0])
    r11, r12, r21, r22 = g11 - 1j*g21, g12 - 1j*g22, g11 + 1j*g21, g12 + 1j*g22          # T g
    q = (0.5*(r11 + 1j*r12), 0.5*(r11 - 1j*r12), 0.5*(r21 + 1j*r22), 0.5*(r21 - 1j*r22))   # T g T^-1
    return (W[0]*q[0] + W[1]*q[2], W[0]*q[1] + W[1]*q[3], W[2]*q[0] + W[3]*q[2], W[2]*q[1] + W[3]*q[3])


G.Wmat = Wmat


def set_rho(rho):
    RHO[0] = float(rho)


def w_of_q(q, th):
    return G.w_of_q(q, th)


Seam, ring = G.Seam, G.ring
