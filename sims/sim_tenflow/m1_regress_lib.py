"""1D helpers shared by m1_regress.py and m4_signal.py: graded 1D mesh, coin walk, positive-band packet."""
import numpy as np


def make_mesh(Ufun, X, m):
    """cells of a 1D mesh with density exp(2U) per unit coordinate length on [0, X) (ring): coordinates of the cells, coin angles"""
    xs = np.linspace(0.0, X, 40*int(X) + 1)
    dens = np.exp(2*Ufun(xs))
    n = np.concatenate([[0.0], np.cumsum(0.5*(dens[1:] + dens[:-1])*np.diff(xs))])
    N = int(np.floor(n[-1] + 1e-9))                 # whole cells; the leftover fraction of a cell sits at the ring seam, far from every packet
    xc = np.interp(np.arange(N) + 0.5, n, xs)        # (first run rounded N and rescaled the density by N/n: a uniform 1e-4 bias, see m1_firstrun_measurement_bugs.txt)
    return xc, m*np.exp(-Ufun(xc)), n[-1]


def walk(psi, th, T):
    c, s = np.cos(th), 1j*np.sin(th)
    for _ in range(T):
        r, l = c*psi[0] + s*psi[1], s*psi[0] + c*psi[1]
        psi = np.array([np.roll(r, 1), np.roll(l, -1)])
    return psi


def packet(N, j0, sig, k, m):
    """positive-band Gaussian (uniform coin angle m around it)"""
    j = np.arange(N)
    g = np.exp(-((j - j0)**2)/(4*sig*sig) + 1j*k*j)
    G = np.fft.fft(g)
    q = 2*np.pi*np.fft.fftfreq(N)
    if m == 0:
        return np.array([g, 0*g])/np.linalg.norm(g)
    E = np.arccos(np.cos(m)*np.cos(q))
    # U_q = diag(e^-iq, e^iq) C(m); positive band eigenvalue exp(-iE): projector (U - lam2)/(lam - lam2) applied to spinor (1, -1)
    lam, lam2 = np.exp(-1j*E), np.exp(1j*E)
    U11, U12 = np.exp(-1j*q)*np.cos(m), np.exp(-1j*q)*1j*np.sin(m)
    U21, U22 = np.exp(1j*q)*1j*np.sin(m), np.exp(1j*q)*np.cos(m)
    a, b = G, -G
    r = ((U11 - lam2)*a + U12*b)/(lam - lam2)
    l = (U21*a + (U22 - lam2)*b)/(lam - lam2)
    psi = np.array([np.fft.ifft(r), np.fft.ifft(l)])
    return psi/np.linalg.norm(psi)
