"""sim_edge5 shared helpers: the item-8 gravimeter block (sim_edge4/item8) with a burn-order / burn-interval switch,
a Galilean (split-step Schroedinger) control, and the exact g = 0 momentum-slice solver."""
import ctypes
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'sim_edge4', 'item8'))
import eikonal                      # noqa: E402
import run8                         # noqa: E402  (packet, pulse, gravimeter, burn_factor, old LIB)
from run8 import packet, pulse, gravimeter, burn_factor, ptr   # noqa: E402,F401

RES = os.path.join(HERE, 'results')
LIB5 = ctypes.CDLL(os.path.join(HERE, 'libwalk5.so'))
DP = ctypes.POINTER(ctypes.c_double)
LIB5.dm_evolve5.restype = None
LIB5.dm_evolve5.argtypes = [DP, ctypes.c_long, ctypes.c_long, ctypes.c_double, ctypes.c_double, ctypes.c_double, DP, ctypes.c_int,
                            ctypes.c_long, ctypes.c_long, ctypes.c_long]
BASE = dict(run8.TH.G8_DM)          # n=1024, theta0=0.3, kappa=0.06, T=400, g=1e-4, sigma0=36, b=0.05, sm=0.06, R0=3
BASE['xc'] = 560.0


def Ftable(n, b, sm, R0, power=1.0):
    F = burn_factor(n, b, sm, R0)
    return np.array([F(float(d)) for d in range(n)])**power


def dm_walk(n, th, kap, T, g, sd, xc, Farr, order=0, every=1, phase=0, old=False):
    """Fringe amplitude C of the density-matrix block.  order 0: burn after the hop (sim_edge4); 1: before the mix."""
    psi = pulse(packet(n, xc, sd, th), math.pi/2, kap)
    rho = np.ascontiguousarray(np.einsum('ax,by->abxy', psi[:2], np.conj(psi[2:])))
    fp = ptr(Farr) if Farr is not None else None
    x = np.arange(n)
    ph = np.exp(-1j*kap*x)
    for half in (0, 1):
        if old:
            run8.LIB.dm_evolve(ptr(rho), n, T, th, g, xc, fp)
        else:
            LIB5.dm_evolve5(ptr(rho), n, T, th, g, xc, fp, order, every, phase, half*T)
        if half == 0:
            rho = np.ascontiguousarray(np.conj(rho.transpose(1, 0, 3, 2))*ph[None, None, :, None]*ph[None, None, None, :])
    return complex(sum((np.diagonal(rho[a, a])*np.exp(1j*kap*x)).sum() for a in (0, 1)))


def measure(n, th, kap, T, g, sd, xc, Farr, order=0, every=1, phase=0, with_g0=True):
    """Burn-induced shifts of the raw fringe at g and at g = 0, and of the gravity phase (g minus g = 0)."""
    Cg, n2, _, _ = gravimeter(n, T, th, kap, g, sd, xc)
    Bg = dm_walk(n, th, kap, T, g, sd, xc, Farr, order, every, phase)
    fr = eikonal.fringe(th, g, xc, xc, kap, T, dense=True)
    sep = np.abs(fr['sep'](np.arange(1, 2*T + 1, dtype=float)))
    lnF = np.log(Farr)
    idx = np.arange(n)
    pred = float(-np.interp(sep, idx, lnF).sum())
    r = dict(n=n, theta=th, kappa=kap, T=T, g=g, sigma=sd, order=order, every=every, phase=phase, v=kap/math.tan(th),
             shift_g=float(np.angle(Bg*np.conj(Cg))), exp_meas=-math.log(abs(Bg)/abs(Cg)), exp_pred=pred, vis_noburn=2*abs(Cg)/n2,
             max_sep=float(sep.max()), one_minus_Fsat=float(1 - Farr[n//2]))
    if with_g0:
        C0, _, _, _ = gravimeter(n, T, th, kap, 0.0, sd, xc)
        B0 = dm_walk(n, th, kap, T, 0.0, sd, xc, Farr, order, every, phase)
        ref, _ = eikonal.gravity_phase(th, g, xc, xc, kap, T)
        gn, gb = float(np.angle(Cg*np.conj(C0))), float(np.angle(Bg*np.conj(B0)))
        r.update(shift_0=float(np.angle(B0*np.conj(C0))), grav_noburn=gn, grav_burn=gb, grav_shift=float(np.angle(Bg*np.conj(B0)*np.conj(Cg*np.conj(C0)))),
                 eikonal=ref, grav_rel_noburn=gn/ref - 1)
    return r


# ----------------------------------------------------------------------------------------------- g = 0, exact slice
def slice_g0(n, th, kap, T, sd, Farr, order=0, band='walk', x0=None):
    """Exact g = 0 fringe amplitude with burns from the momentum slice S(k) = rho~(k, k + kappa) (2 x 2 per k).
    band: 'walk' = full two-band walk (the density-matrix dynamics restricted to its closed slice);
          'lattice1' / 'dirac1' / 'parab1' = one band only, phase exp(-i (w(k) - w(k + kappa))) per tick with
          w = arccos(cos th cos k), sqrt(th^2 + k^2), th + k^2 / (2 tan th).
    Returns (C_burn, C_noburn)."""
    x0 = n/2 if x0 is None else x0
    k = 2*np.pi*np.fft.fftfreq(n)
    psi0 = packet(n, x0, sd, th)[:2]
    pk = np.fft.fft(psi0, axis=1)                               # (2, n)
    c, s = math.cos(th), math.sin(th)

    def W(kk):
        U = np.array([[c, 1j*s], [1j*s, c]])
        return np.stack([np.exp(-1j*kk)[:, None]*U[0][None, :], np.exp(1j*kk)[:, None]*U[1][None, :]], axis=1)   # (n, 2, 2)

    out = []
    for F in (Farr, None):
        if band == 'walk':
            S = 0.5j*np.einsum('ak,bk->kab', pk, np.conj(pk))
            Wl, Wr = W(k), np.conj(W(k + kap).transpose(0, 2, 1))

            def step(S):
                return Wl @ S @ Wr

            def dag(S):
                return np.conj(S.transpose(0, 2, 1))
        else:
            w = {'lattice1': lambda q: np.arccos(c*np.cos(q)), 'dirac1': lambda q: np.sqrt(th*th + q*q),
                 'parab1': lambda q: th + q*q/(2*math.tan(th))}[band]
            S = 0.5j*(np.abs(pk)**2).sum(axis=0)
            fac = np.exp(-1j*(w(k) - w(k + kap)))

            def step(S):
                return fac*S

            def dag(S):
                return np.conj(S)

        def burn(S):
            if F is None:
                return S
            return np.fft.fft(np.fft.ifft(S, axis=0)*(F[:, None, None] if S.ndim == 3 else F), axis=0)

        for half in (0, 1):
            for _t in range(T):
                if order == 1:
                    S = burn(S)
                S = step(S)
                if order == 0:
                    S = burn(S)
            if half == 0:
                S = dag(S)
        out.append(complex(np.trace(S, axis1=1, axis2=2).sum()/n) if S.ndim == 3 else complex(S.sum()/n))
    return out[0], out[1]


# ----------------------------------------------------------------------------------------------- Galilean control
def dm_galilean(n, m, kap, T, acc, sd, xc, Farr, order=0, Fcomplex=None):
    """Same interferometer and burn factor for a Schroedinger particle: per tick exp(-i V/2) exp(-i k^2/2m) exp(-i V/2),
    V = m acc (x - xc).  Quadratic Hamiltonian: the fringe phase must not move (theorem in analytic.txt)."""
    x = np.arange(n)
    k = 2*np.pi*np.fft.fftfreq(n)
    g0 = np.exp(-((x - xc)/sd)**2/4.0)
    g0 = g0/np.sqrt((g0**2).sum())
    psi1, psi2 = math.sqrt(0.5)*g0, -1j*math.sqrt(0.5)*np.exp(1j*kap*x)*g0
    rho = np.outer(psi1, np.conj(psi2))
    hv = np.exp(-0.5j*m*acc*(x - xc))
    kin = np.exp(-0.5j*k*k/m)
    PV, PK = np.outer(hv, np.conj(hv)), np.outer(kin, np.conj(kin))
    Fm = None
    if Farr is not None or Fcomplex is not None:
        Fa = Fcomplex if Fcomplex is not None else Farr
        Fm = Fa[(x[:, None] - x[None, :]) % n]
    ph = np.exp(-1j*kap*x)
    for half in (0, 1):
        for _t in range(T):
            if order == 1 and Fm is not None:
                rho = rho*Fm
            rho = rho*PV
            # rho(x, x') -> K rho K^dagger: forward transform on rows index, inverse convention on the conjugate index
            r = np.fft.fft(rho, axis=0)
            r = np.fft.ifft(r, axis=1)
            r = r*np.outer(kin, np.conj(kin[(-np.arange(n)) % n]))
            r = np.fft.ifft(r, axis=0)
            rho = np.fft.fft(r, axis=1)*PV
            if order == 0 and Fm is not None:
                rho = rho*Fm
        if half == 0:
            rho = np.conj(rho.T)*ph[:, None]*ph[None, :]
    del PK
    return complex((np.diagonal(rho)*np.exp(1j*kap*x)).sum())


# ------------------------------------------------------------------------- slice solver with a uniform force (potential)
def slice_run(n, th, kap, T, sd, Farr, f=0.0, order=0, band='walk', mass=None):
    """Exact fringe amplitude from the closed momentum slice S(k) = rho~(k, k + kappa) when gravity is a linear potential
    V = f x (everything that multiplies rho(x, x') by a function of x - x' keeps the slice closed):
    per tick  exp(-i V/2) [kinetic step] exp(-i V/2), then (order 0) or before (order 1) the burn factor F(x - x').
    band: 'walk' (two-band walk, uniform theta), or one band 'lattice1' / 'dirac1' / 'parab1'
          (w = arccos(cos th cos k), sqrt(m^2 + k^2) with m = th, m + k^2/2m with m = tan th unless mass is given).
    Farr may be None.  Returns C."""
    k = 2*np.pi*np.fft.fftfreq(n)
    d = np.fft.fftfreq(n)*n
    pk = np.fft.fft(packet(n, n/2, sd, th)[:2], axis=1)
    c, s = math.cos(th), math.sin(th)
    if band == 'walk':
        U = np.array([[c, 1j*s], [1j*s, c]])

        def Wm(kk):
            return np.stack([np.exp(-1j*kk)[:, None]*U[0][None, :], np.exp(1j*kk)[:, None]*U[1][None, :]], axis=1)
        S = 0.5j*np.einsum('ak,bk->kab', pk, np.conj(pk))
        Wl, Wr = Wm(k), np.conj(Wm(k + kap).transpose(0, 2, 1))
        step = lambda X: Wl @ X @ Wr                                   # noqa: E731
        dag = lambda X: np.conj(X.transpose(0, 2, 1))                  # noqa: E731
        ex = (slice(None), None, None)
    else:
        m = mass if mass is not None else (math.tan(th) if band == 'parab1' else th)
        w = {'lattice1': lambda q: np.arccos(c*np.cos(q)), 'dirac1': lambda q: np.sqrt(m*m + q*q), 'parab1': lambda q: m + q*q/(2*m)}[band]
        S = 0.5j*(np.abs(pk)**2).sum(axis=0)
        fac = np.exp(-1j*(w(k) - w(k + kap)))
        step = lambda X: fac*X                                         # noqa: E731
        dag = np.conj
        ex = (slice(None),)
    half_p = np.exp(-0.5j*f*d)
    Fd = np.ones(n) if Farr is None else np.asarray(Farr, float)
    pre = (half_p*(Fd if order == 1 else 1.0))[ex]
    post = (half_p*(Fd if order == 0 else 1.0))[ex]
    both = post*pre
    for half in (0, 1):
        sd_ = np.fft.ifft(S, axis=0)*pre
        for t in range(T):
            S = step(np.fft.fft(sd_, axis=0))
            sd_ = np.fft.ifft(S, axis=0)*(both if t < T - 1 else post)
        S = np.fft.fft(sd_, axis=0)
        if half == 0:
            S = dag(S)
    return complex(np.trace(S, axis1=1, axis2=2).sum()/n) if S.ndim == 3 else complex(S.sum()/n)


def slice_measure(n, th, kap, T, sd, Farr, f, order=0, band='walk', mass=None):
    a = (n, th, kap, T, sd)
    Bg, Cg = slice_run(*a, Farr, f, order, band, mass), slice_run(*a, None, f, order, band, mass)
    B0, C0 = slice_run(*a, Farr, 0.0, order, band, mass), slice_run(*a, None, 0.0, order, band, mass)
    return dict(shift_g=float(np.angle(Bg/Cg)), shift_0=float(np.angle(B0/C0)), grav_shift=float(np.angle(Bg/Cg*np.conj(B0/C0))),
                grav_noburn=float(np.angle(Cg/C0)), exp_g=-math.log(abs(Bg/Cg)), exp_0=-math.log(abs(B0/C0)), vis_noburn=2*abs(Cg))
