"""Test A library: C walk kernel (walk.c), positive-band packet, band / wavenumber diagnostics, physical constants.

Where the accumulator lives (plan V2): the walk has no hop counter.  The only per-tick number a cell applies to a packet is the coin
angle theta = m f(x) (rule 9/10 of REVIEW.md: mixing angle m x f every tick).  A finite-precision version stores that angle as an
integer number of quanta eps = 2^-b rad, one register per (cell, packet kind):
   'round'  the cell applies eps * round(theta / eps) every tick (no memory);
   'carry'  the cell applies eps * floor(theta / eps) and keeps the fractional remainder in an accumulator; when the accumulator
            overflows it applies one extra quantum on that tick (Bresenham / DDA), so the long-run mean angle is exact."""
import ctypes
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(HERE, 'libawalk.so'))
_cp = np.ctypeslib.ndpointer(np.complex128, flags='C_CONTIGUOUS')
_dp = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
_up = np.ctypeslib.ndpointer(np.uint64, flags='C_CONTIGUOUS')
_lib.walk_static.argtypes = [_cp, _cp, ctypes.c_long, ctypes.c_long, _dp]
_lib.walk_carry.argtypes = [_cp, _cp, ctypes.c_long, ctypes.c_long, _dp, _up, _up, ctypes.c_double]
_lib.walk_static.restype = _lib.walk_carry.restype = None

# constants (CODATA 2018)
hbar, c_light, G = 1.054571817e-34, 2.99792458e8, 6.67430e-11
m_e, m_p, u = 9.1093837015e-31, 1.67262192369e-27, 1.66053906660e-27
t_P = math.sqrt(hbar*G/c_light**5)
CELL_BOUND = 8.0e-28                       # m, REVIEW.md live prediction 4 (LHAASO GRB 221009A): cell size below this
TICK_MAX = CELL_BOUND/c_light              # s: the longest tick allowed if one tick = one cell of light travel


def walk_static(psi, th, T):
    """psi: array (2, N) complex; returns the state after T ticks with fixed coin angles th (N)"""
    R, L = np.ascontiguousarray(psi[0]).copy(), np.ascontiguousarray(psi[1]).copy()
    _lib.walk_static(R, L, len(R), int(T), np.ascontiguousarray(th, dtype=np.float64))
    return np.array([R, L])


class Carry:
    """carry rule for angles th (N) with quantum eps; phases: 'zero', 'random' (seed), or an array in [0, 1)"""

    def __init__(self, th, eps, phases='zero', seed=1):
        q = np.asarray(th, dtype=np.float64)/eps
        self.base = np.floor(q)
        self.frac = np.minimum((q - self.base)*2.0**64, 2.0**64 - 2048).astype(np.uint64)      # 64-bit fraction of one quantum
        self.eps = float(eps)
        if isinstance(phases, str):
            a = np.zeros(len(q)) if phases == 'zero' else np.random.default_rng(seed).random(len(q))
        else:
            a = np.asarray(phases, dtype=np.float64)
        self.acc = np.minimum(a*2.0**64, 2.0**64 - 2048).astype(np.uint64)

    def walk(self, psi, T):
        R, L = np.ascontiguousarray(psi[0]).copy(), np.ascontiguousarray(psi[1]).copy()
        _lib.walk_carry(R, L, len(R), int(T), self.base, self.frac, self.acc, self.eps)
        return np.array([R, L])


def packet(N, j0, sig, k, m):
    """positive-band Gaussian for a uniform coin angle m (copied from sim_tenflow/m1_regress_lib.py); density std = sig"""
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


def bands(psi, m):
    """(mean energy with both bands counted positive, negative-band share, share at |k| > pi/4, |psi(k)|^2 and k) for coin angle m"""
    n = psi.shape[1]
    q = 2*np.pi*np.fft.fftfreq(n)
    Rk, Lk = np.fft.fft(psi[0])/math.sqrt(n), np.fft.fft(psi[1])/math.sqrt(n)
    E = np.arccos(np.cos(m)*np.cos(q))
    lam, lam2 = np.exp(-1j*E), np.exp(1j*E)
    U11, U12 = np.exp(-1j*q)*np.cos(m), np.exp(-1j*q)*1j*np.sin(m)
    U21, U22 = np.exp(1j*q)*1j*np.sin(m), np.exp(1j*q)*np.cos(m)
    pr = ((U11 - lam2)*Rk + U12*Lk)/(lam - lam2)
    pl = (U21*Rk + (U22 - lam2)*Lk)/(lam - lam2)
    tot = np.abs(Rk)**2 + np.abs(Lk)**2
    pos = np.abs(pr)**2 + np.abs(pl)**2
    return dict(energy=float((tot*E).sum()), neg=float((tot - pos).sum()), hik=float(tot[np.abs(q) > np.pi/4].sum()), spec=tot, q=q)


def centroid(psi, xc):
    p = (np.abs(psi)**2).sum(0)
    return float(p @ (np.arange(len(p)) - xc))


def infid(a, b):
    return 1.0 - abs(np.vdot(a, b))**2
