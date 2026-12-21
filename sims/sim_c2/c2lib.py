"""C2 design study: rules, dispersion relations and 1D wave machinery (numpy).  See thresholds.py for the candidates.

1D step: coin [[cos th, i sin th], [i sin th, cos th]] on (R, L) in every cell, then R hops +1, L hops -1.
Rule A/C: th(x) = m f(x) + (-1)^x chi(x), cos chi = t0 f^p (p = 2: A, p = 1: C).  Rule B: chi = 0.
A state on even sites at even steps stays in that sector; its two-step operator is translation invariant.
"""
import math

import numpy as np


def cos_chi(f, t0=1.0, p=2):
    return t0*np.asarray(f, float)**p


def theta_field(x, f, m, t0=1.0, p=2):
    """coin angle per cell; p = 0 and t0 = 1 gives rule B"""
    chi = np.arccos(np.clip(cos_chi(f, t0, p), -1.0, 1.0))
    return m*f + np.where(x % 2 == 0, 1.0, -1.0)*chi


def H1(k, m, f, t0=1.0, p=2):
    """1D phase per step of the two-step operator (exact)."""
    c2 = 2*cos_chi(f, t0, p)**2 - 1
    u = np.cos(2*m*f)*np.cos(k)**2 - c2*np.sin(k)**2
    return 0.5*np.arccos(np.clip(u, -1, 1))


def vg1(k, m, f, t0=1.0, p=2):
    c2 = 2*cos_chi(f, t0, p)**2 - 1
    u = np.cos(2*m*f)*np.cos(k)**2 - c2*np.sin(k)**2
    return 0.5*(np.cos(2*m*f) + c2)*np.sin(2*k)/np.sqrt(1 - u*u)


def step1d(R, L, c, s, nsteps, phase=None):
    for _ in range(nsteps):
        Rn = c*R + 1j*s*L
        Ln = 1j*s*R + c*L
        if phase is not None:
            Rn *= phase
            Ln *= phase
        R = np.roll(Rn, 1)
        L = np.roll(Ln, -1)
    return R, L


def bloch2(q, al, be):
    """two-step Bloch matrix T C(be) T C(al) for a state on the sites whose coin is al; q = fine wavenumber (array)."""
    e = np.exp(-1j*q)
    ca, sa, cb, sb = math.cos(al), math.sin(al), math.cos(be), math.sin(be)
    # C(al) then T: rows (R, L)
    a11, a12, a21, a22 = e*ca, e*1j*sa, np.conj(e)*1j*sa, np.conj(e)*ca
    b11, b12, b21, b22 = e*cb, e*1j*sb, np.conj(e)*1j*sb, np.conj(e)*cb
    return (b11*a11 + b12*a21, b11*a12 + b12*a22, b21*a11 + b22*a21, b21*a12 + b22*a22)


def band_packet(N, x0, sigma, k0, al, be, band=+1):
    """Gaussian on even sites, projected on one band of the two-step operator (eigenvalue exp(-i band W), W in (0, pi)).
    al: coin angle on even sites, be: on odd sites.  Returns R, L (length N, zero on odd sites), norm 1."""
    M = N//2
    xe = 2*np.arange(M)
    g = np.exp(-((xe - x0)/sigma)**2/4.0)*np.exp(1j*k0*xe)
    q = np.pi*np.fft.fftfreq(M)                       # fine wavenumber, exp(i q x) on x = 2j
    w11, w12, w21, w22 = bloch2(q, al, be)
    ctr = 0.5*(w11 + w22)                              # = cos W (real for SU(2))
    W = np.arccos(np.clip(ctr.real, -1, 1))
    lam = np.exp(-1j*band*W)
    # eigenvector (v1, v2): (w11 - lam) v1 + w12 v2 = 0, or (w22 - lam) v2 + w21 v1 = 0; take the better-conditioned one
    v1a, v2a = -w12, (w11 - lam)
    v1b, v2b = (w22 - lam), -w21
    na, nb = np.abs(v1a)**2 + np.abs(v2a)**2, np.abs(v1b)**2 + np.abs(v2b)**2
    use = na >= nb
    v1, v2 = np.where(use, v1a, v1b), np.where(use, v2a, v2b)
    nv = np.sqrt(np.abs(v1)**2 + np.abs(v2)**2)
    nv[nv == 0] = 1.0
    v1, v2 = v1/nv, v2/nv
    G = np.fft.fft(g)
    # trial spinor: the eigenvector itself weighted by the Gaussian (pure band state)
    r, l = np.fft.ifft(G*v1), np.fft.ifft(G*v2)
    # fix the arbitrary k-dependent phase of the eigenvector: make it smooth by aligning with (1, 1)/sqrt2 or (1,-1)
    R = np.zeros(N, complex)
    L = np.zeros(N, complex)
    R[::2], L[::2] = r, l
    n = math.sqrt((np.abs(R)**2 + np.abs(L)**2).sum())
    return R/n, L/n


def smooth_band_packet(N, x0, sigma, k0, al, be, band=+1, trial=(1.0, 0.0)):
    """As band_packet but by PROJECTING a trial spinor Gaussian on the band (no eigenvector phase ambiguity)."""
    M = N//2
    xe = 2*np.arange(M)
    g = np.exp(-((xe - x0)/sigma)**2/4.0)*np.exp(1j*k0*xe)
    q = np.pi*np.fft.fftfreq(M)
    w11, w12, w21, w22 = bloch2(q, al, be)
    W = np.arccos(np.clip((0.5*(w11 + w22)).real, -1, 1))
    lam, lam2 = np.exp(-1j*band*W), np.exp(1j*band*W)
    G1, G2 = np.fft.fft(g*trial[0]), np.fft.fft(g*trial[1])
    # projector on eigenvalue lam of a 2x2 with eigenvalues lam, lam2:  P = (Wm - lam2)/(lam - lam2)
    den = lam - lam2
    den[np.abs(den) < 1e-14] = 1.0
    P1 = ((w11 - lam2)*G1 + w12*G2)/den
    P2 = (w21*G1 + (w22 - lam2)*G2)/den
    R = np.zeros(N, complex)
    L = np.zeros(N, complex)
    R[::2], L[::2] = np.fft.ifft(P1), np.fft.ifft(P2)
    n = math.sqrt((np.abs(R)**2 + np.abs(L)**2).sum())
    return R/n, L/n


def centroid(R, L, x, window=None):
    """centre of the density; with window = w, only cells within w of the density peak count (keeps stray amplitude,
    e.g. wrong-band leakage of the preparation that has wrapped round the ring, out of the mean)."""
    d = np.abs(R)**2 + np.abs(L)**2
    if window is not None:
        pk = float(x[np.argmax(np.convolve(d, np.ones(65)/65, mode='same'))])
        d = np.where(np.abs(x - pk) <= window, d, 0.0)
    return float((d*x).sum()/d.sum())


# ------------------------------------------------------------------ 2D (per tick: two x-steps, two y-steps)
def cosW2d(qx, qy, c2):
    """massless 2D rule A/C on the checkerboard: cos of the phase per tick (closed form, checked in t1 against the
    Bloch matrices and the stepping code).  c2 = cos 2chi = 2 (t0 f^p)^2 - 1."""
    Sx, Sy = np.sin(qx)**2, np.sin(qy)**2
    Ax, Ay = 1 - Sx*(1 + c2), 1 - Sy*(1 + c2)
    return Ax*Ay - Sx*Sy*(1 - c2*c2)


SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.array([[1, 0], [0, -1]], complex)


def _rot(S, a):
    return math.cos(a)*np.eye(2) - 1j*math.sin(a)*S


def bloch2d(qx, qy, mu, chi, s0=1, sy_rel=1):
    """2x2 Bloch matrix of one tick for the sublattice whose first coin sign is s0.  sy_rel = -1 is the ablation
    'sign by the parity of the stepped coordinate only' on a sublattice where the two signs differ."""
    Bx = _rot(SX, qx)@_rot(SZ, mu - s0*chi)@_rot(SX, qx)@_rot(SZ, mu + s0*chi)
    s1 = s0*sy_rel
    By = _rot(SY, qy)@_rot(SZ, mu - s1*chi)@_rot(SY, qy)@_rot(SZ, mu + s1*chi)
    return By@Bx


def step2d(p1, p2, th, nticks):
    """psi = (p1, p2) on a periodic grid [x, y]; th[x, y] = coin angle (rotation about sigma_z, exp(-i th sigma_z))."""
    e, ec = np.exp(-1j*th), np.exp(1j*th)
    r2 = 1/math.sqrt(2)
    for _ in range(nticks):
        for _rep in range(2):                       # x-steps: shift in the sigma_x basis
            p1, p2 = e*p1, ec*p2
            a, b = p1 + p2, p1 - p2                  # sigma_x = +1, -1 (the two 1/sqrt2 applied as one exact 0.5)
            a, b = np.roll(a, 1, 0), np.roll(b, -1, 0)
            p1, p2 = (a + b)*0.5, (a - b)*0.5
        for _rep in range(2):                       # y-steps: shift in the sigma_y basis
            p1, p2 = e*p1, ec*p2
            a, b = p1 - 1j*p2, p1 + 1j*p2            # sigma_y = +1, -1
            a, b = np.roll(a, 1, 1), np.roll(b, -1, 1)
            p1, p2 = (a + b)*0.5, 0.5j*(a - b)
    return p1, p2
