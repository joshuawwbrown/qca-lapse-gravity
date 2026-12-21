"""1D two-component walk (rule A coin at f = 1): each tick  d -> cos(th) d + i sin(th) (-d), then one hop along d.
Dispersion cos E = cos th cos k; group velocity v = cos th sin k / sin E.  th = m (rest phase per tick), k = momentum
(phase per cell).  Used by tests 4 (two-arm interference) and 1 (kinematics)."""
import numpy as np


def energy(th, k):
    return np.arccos(np.cos(th)*np.cos(k))


def velocity(th, k):
    return np.cos(th)*np.sin(k)/np.sin(energy(th, k))


def packet(N, th, k0, sigma, x0=None):
    """Gaussian packet on the positive-energy, branch of the walk with coin th, centred at x0 with mean momentum k0"""
    x0 = N//4 if x0 is None else x0
    k = 2*np.pi*np.fft.fftfreq(N)
    c, s = np.cos(th), np.sin(th)
    E = np.arccos(c*np.cos(k))
    # eigenvector of U(k) = diag(e^{-ik}, e^{ik}) [[c, i s], [i s, c]] with eigenvalue e^{-iE}:  (c e^{-ik} - e^{-iE}) a + i s e^{-ik} b = 0
    if abs(s) < 1e-14:
        a, b = np.ones(N, complex), np.zeros(N, complex)
    else:
        a = -1j*s*np.exp(-1j*k)
        b = c*np.exp(-1j*k) - np.exp(-1j*E)
        n = np.sqrt(abs(a)**2 + abs(b)**2)
        a, b = a/n, b/n
    dk = (k - k0 + np.pi) % (2*np.pi) - np.pi
    g = np.exp(-dk**2*sigma**2 - 1j*k*x0)
    psi = np.stack([np.fft.ifft(a*g), np.fft.ifft(b*g)])
    return psi/np.sqrt((abs(psi)**2).sum())


def step(psi, th):
    c, s = np.cos(th), np.sin(th)
    r = c*psi[0] + 1j*s*psi[1]
    l = c*psi[1] + 1j*s*psi[0]
    return np.stack([np.roll(r, 1), np.roll(l, -1)])


def evolve(psi, th, T):
    for _ in range(T):
        psi = step(psi, th)
    return psi


def centroid(psi):
    p = (abs(psi)**2).sum(0)
    return float((p*np.arange(psi.shape[1])).sum()/p.sum())


def translate(psi, s):
    """shift the packet by s cells (s may be fractional)"""
    k = 2*np.pi*np.fft.fftfreq(psi.shape[1])
    return np.fft.ifft(np.fft.fft(psi, axis=1)*np.exp(-1j*k*s), axis=1)
