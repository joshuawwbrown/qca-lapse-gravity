"""Test B library: C kernels (kernel.c), packets, constants, small quantum-information helpers."""
import ctypes
import itertools
import math
import os

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(HERE, 'libbkernel.so'))
_cp = np.ctypeslib.ndpointer(np.complex128, flags='C_CONTIGUOUS')
_dp = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
_lp = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
_lib.walk_static.argtypes = [_cp, _cp, ctypes.c_long, ctypes.c_long, _dp]
_lib.walk_switch.argtypes = [_cp, _cp, ctypes.c_long, ctypes.c_long, ctypes.c_long, _dp, _dp, _lp]
_lib.twobody.argtypes = [_cp, ctypes.c_long, ctypes.c_long, ctypes.c_double, _dp]
_lib.walk_static.restype = _lib.walk_switch.restype = _lib.twobody.restype = None

# constants (CODATA 2018)
hbar, c_light, G = 1.054571817e-34, 2.99792458e8, 6.67430e-11
m_e, m_p, u, eV = 9.1093837015e-31, 1.67262192369e-27, 1.66053906660e-27, 1.602176634e-19
t_P = math.sqrt(hbar*G/c_light**5)
l_P, m_P = c_light*t_P, math.sqrt(hbar*c_light/G)


def walk_static(psi, th, T):
    R, L = np.ascontiguousarray(psi[0]).copy(), np.ascontiguousarray(psi[1]).copy()
    _lib.walk_static(R, L, len(R), int(T), np.ascontiguousarray(th, dtype=np.float64))
    return np.array([R, L])


def walk_switch(psi, thA, thB, arrival, T, t0=0):
    R, L = np.ascontiguousarray(psi[0]).copy(), np.ascontiguousarray(psi[1]).copy()
    _lib.walk_switch(R, L, len(R), int(T), int(t0), np.ascontiguousarray(thA, dtype=np.float64), np.ascontiguousarray(thB, dtype=np.float64),
                     np.ascontiguousarray(arrival, dtype=np.int64))
    return np.array([R, L])


def twobody(psi, ms, thp, T):
    """psi: (2, 2, N, N) complex [source mover, test-mass mover, source cell, test-mass cell]; thp[d]: test-mass coin angle at distance d = xp - xs"""
    a = np.ascontiguousarray(psi, dtype=np.complex128).copy()
    N = a.shape[2]
    _lib.twobody(a.reshape(-1), N, int(T), float(ms), np.ascontiguousarray(thp, dtype=np.float64))
    return a


def packet(N, j0, sig, k, m):
    """positive-band Gaussian for a uniform coin angle m (copied from sim_tenflow/m1_regress_lib.py); density std = sig; j0 may be fractional"""
    j = np.arange(N)
    g = np.exp(-((j - j0)**2)/(4*sig*sig) + 1j*k*j)
    Gk = np.fft.fft(g)
    q = 2*np.pi*np.fft.fftfreq(N)
    E = np.arccos(np.cos(m)*np.cos(q))
    lam, lam2 = np.exp(-1j*E), np.exp(1j*E)
    U11, U12 = np.exp(-1j*q)*np.cos(m), np.exp(-1j*q)*1j*np.sin(m)
    U21, U22 = np.exp(1j*q)*1j*np.sin(m), np.exp(1j*q)*np.cos(m)
    a, b = Gk, -Gk
    r = ((U11 - lam2)*a + U12*b)/(lam - lam2)
    l = (U21*a + (U22 - lam2)*b)/(lam - lam2)
    psi = np.array([np.fft.ifft(r), np.fft.ifft(l)])
    return psi/np.linalg.norm(psi)


def mean_k(psi):
    """mean quasi-momentum (rad per cell) of a one-particle state (2, N)"""
    n = psi.shape[1]
    q = 2*np.pi*np.fft.fftfreq(n)
    w = (np.abs(np.fft.fft(psi, axis=1))**2).sum(0)
    return float((w*q).sum()/w.sum())


def ring(x, xs, N):
    d = np.abs(x - xs)
    return np.minimum(d, N - d)


def lorentz(x, xs, w, N):
    return 1.0/(1.0 + (ring(x, xs, N)/w)**2)


def trace_norm_mixture(vecs, coefs):
    """trace norm of sum_i coefs[i] |v_i><v_i| (v_i need not be orthogonal): sum of |eigenvalues| of C G"""
    V = np.array([v.reshape(-1) for v in vecs])
    Gm = V.conj() @ V.T
    ev = np.linalg.eigvals(np.diag(coefs) @ Gm)
    return float(np.abs(ev.real).sum())


def negativity(rho, dA, dB):
    """negativity of a density matrix on C^dA x C^dB (partial transpose on A): sum of |negative eigenvalues|"""
    r = rho.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA*dB, dA*dB)
    ev = np.linalg.eigvalsh(0.5*(r + r.conj().T))
    return float(-ev[ev < 0].sum()), float(ev.min())


def r4_lp(thetas):
    """R4 (hidden place h fixed at the split, read perfectly by Bob).  Alice measures X first, so the law P(h, a | X) cannot depend on the angle
    Bob picks later.  Smallest summed total-variation distance of Bob's (h, port) statistics between Alice Z and Alice X over all such laws
    (copied from sim_dec20_critique/r4_lp.py)."""
    K = len(thetas)
    idx = list(itertools.product((0, 1), repeat=3))
    nv = K*8 + K*4
    cost = np.zeros(nv)
    cost[K*8:] = 0.5
    Aeq, beq, Aub, bub = [], [], [], []
    for k, th in enumerate(thetas):
        for a in (0, 1):
            for b in (0, 1):
                row = np.zeros(nv)
                for j, (h, a_, b_) in enumerate(idx):
                    if a_ == a and b_ == b:
                        row[k*8 + j] = 1
                Aeq.append(row)
                beq.append(0.25*(1 + (1 if a == b else -1)*math.sin(2*th)))
        if k > 0:
            for h in (0, 1):
                for a in (0, 1):
                    row = np.zeros(nv)
                    for j, (h_, a_, b_) in enumerate(idx):
                        if h_ == h and a_ == a:
                            row[k*8 + j] = 1
                            row[j] = -1
                    Aeq.append(row)
                    beq.append(0.0)
        for q, (h, b) in enumerate(itertools.product((0, 1), repeat=2)):
            pz = 0.5*(math.cos(th)**2 if h == b else math.sin(th)**2)
            row = np.zeros(nv)
            for j, (h_, a_, b_) in enumerate(idx):
                if h_ == h and b_ == b:
                    row[k*8 + j] = 1
            r1 = row.copy()
            r1[K*8 + k*4 + q] = -1
            Aub.append(r1)
            bub.append(pz)
            r2 = -row
            r2[K*8 + k*4 + q] = -1
            Aub.append(r2)
            bub.append(-pz)
    r = linprog(cost, A_ub=np.array(Aub), b_ub=bub, A_eq=np.array(Aeq), b_eq=beq, bounds=[(0, None)]*nv)
    return float(r.fun), int(r.status)
