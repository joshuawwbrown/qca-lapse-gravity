"""1D walk machinery for K1 (own code; the staggered coin and the band projection follow sim_c2/c2lib.py).

Step: coin [[cos th, i sin th], [i sin th, cos th]] on (R, L) in every cell, optional phase per tick, then R hops +1
and L hops -1 (optional phase per hop).  th(x) = m F + (-1)^x chi, cos chi = Fh^2  (rule A hop; chi = 0: unslowed).
A state on even sites at even steps stays there.  Phase per step of that sector (exact, c2lib.H1):
    H1 = (1/2) arccos( cos(2 m F) cos^2 k - (2 Fh^4 - 1) sin^2 k ).
A variant is a dict:  clock (F = f in the coin), hop (Fh = f), rect (U = U_off + g ((x - x0) + t)/2 in place of
U_off + g (x - x0)), tilt (phase exp(i w (1 - f(x))) per tick, f from the static U), hop_tilt (theta per hop, signed),
hop_rect (theta on +x hops only)."""
import math

import numpy as np


def bloch2(q, al, be):
    e = np.exp(-1j*q)
    ca, sa, cb, sb = math.cos(al), math.sin(al), math.cos(be), math.sin(be)
    a11, a12, a21, a22 = e*ca, e*1j*sa, np.conj(e)*1j*sa, np.conj(e)*ca
    b11, b12, b21, b22 = e*cb, e*1j*sb, np.conj(e)*1j*sb, np.conj(e)*cb
    return (b11*a11 + b12*a21, b11*a12 + b12*a22, b21*a11 + b22*a21, b21*a12 + b22*a22)


def band_packet(N, x0, sigma, k0, al, be, trial=(1.0, -1.0)):
    """Gaussian on even sites (density std sigma) projected on the positive band of the two-step operator."""
    M = N//2
    xe = 2*np.arange(M)
    g = np.exp(-((xe - x0)/sigma)**2/4.0)*np.exp(1j*k0*xe)
    q = np.pi*np.fft.fftfreq(M)
    w11, w12, w21, w22 = bloch2(q, al, be)
    W = np.arccos(np.clip((0.5*(w11 + w22)).real, -1, 1))
    lam, lam2 = np.exp(-1j*W), np.exp(1j*W)
    G1, G2 = np.fft.fft(g*trial[0]), np.fft.fft(g*trial[1])
    den = lam - lam2
    den[np.abs(den) < 1e-14] = 1.0
    P1 = ((w11 - lam2)*G1 + w12*G2)/den
    P2 = (w21*G1 + (w22 - lam2)*G2)/den
    R, L = np.zeros(N, complex), np.zeros(N, complex)
    R[::2], L[::2] = np.fft.ifft(P1), np.fft.ifft(P2)
    n = math.sqrt((np.abs(R)**2 + np.abs(L)**2).sum())
    R, L = R/n, L/n
    dens = np.abs(np.fft.fft(R[::2]))**2 + np.abs(np.fft.fft(L[::2]))**2
    return R, L, q, dens/dens.sum()


def U_of(x, t, par, v):
    if v.get('rect'):
        return par['U_off'] + 0.5*par['g']*((x - par['x0']) + t)
    return par['U_off'] + par['g']*(x - par['x0'])


def H_eik(x, k, t, m, par, v):
    """the variant's phase per step (rays: dx/dt = dH/dk, dk/dt = -dH/dx)"""
    f = np.exp(-U_of(x, t, par, v))
    F = f if v.get('clock') else 1.0
    Fh = f if v.get('hop') else 1.0
    kk = k - v.get('hop_tilt', 0.0) - 0.5*v.get('hop_rect', 0.0)
    u = np.cos(2*m*F)*np.cos(kk)**2 - (2*Fh**4 - 1)*np.sin(kk)**2
    H = 0.5*np.arccos(np.clip(u, -1, 1))
    if v.get('tilt'):
        H = H - v['tilt']*(1 - np.exp(-(par['U_off'] + par['g']*(x - par['x0']))))
    return H


def eikonal_bundle(m, par, v, q, dens, dt=4.0):
    """rays from x0 for every momentum that carries weight; returns sample times and the weighted mean position"""
    keep = dens > 1e-10*dens.max()
    k, w = q[keep].astype(float), dens[keep]/dens[keep].sum()
    x = np.full(k.shape, float(par['x0']))
    dk, dx = 1e-6, 0.5

    def rhs(x, k, t):
        vx = (H_eik(x, k + dk, t, m, par, v) - H_eik(x, k - dk, t, m, par, v))/(2*dk)
        fk = -(H_eik(x + dx, k, t, m, par, v) - H_eik(x - dx, k, t, m, par, v))/(2*dx)
        return vx, fk
    n = int(round(par['T']/dt))
    stride = max(1, int(round(par['every']/dt)))
    ts, xs = [0.0], [float((w*x).sum())]
    for i in range(n):
        t = i*dt
        a1, b1 = rhs(x, k, t)
        a2, b2 = rhs(x + 0.5*dt*a1, k + 0.5*dt*b1, t + 0.5*dt)
        a3, b3 = rhs(x + 0.5*dt*a2, k + 0.5*dt*b2, t + 0.5*dt)
        a4, b4 = rhs(x + dt*a3, k + dt*b3, t + dt)
        x = x + dt*(a1 + 2*a2 + 2*a3 + a4)/6
        k = k + dt*(b1 + 2*b2 + 2*b3 + b4)/6
        if (i + 1) % stride == 0:
            ts.append((i + 1)*dt)
            xs.append(float((w*x).sum()))
    return np.array(ts), np.array(xs)


def run_wave(m, k0, par, v):
    """returns sample times, centroid, |norm^2 - 1|, and the packet's momentum density (q, dens)"""
    N, T = par['N'], par['T']
    x = np.arange(N)
    sgn = np.where(x % 2 == 0, 1.0, -1.0)

    def coin(t):
        f = np.exp(-U_of(x, t, par, v))
        F = f if v.get('clock') else np.ones(N)
        chi = np.arccos(np.clip(f**2, -1, 1)) if v.get('hop') else 0.0
        th = m*F + sgn*chi
        return np.cos(th), np.sin(th)
    c, s = coin(0)
    f0 = math.exp(-par['U_off'])
    chi0 = math.acos(f0**2) if v.get('hop') else 0.0
    mF0 = m*f0 if v.get('clock') else m
    R, L, q, dens = band_packet(N, par['x0'], par['sigma'], k0, mF0 + chi0, mF0 - chi0)
    ph = None
    if v.get('tilt'):
        ph = np.exp(1j*v['tilt']*(1 - np.exp(-(par['U_off'] + par['g']*(x - par['x0'])))))
    hR = np.exp(1j*(v.get('hop_tilt', 0.0) + v.get('hop_rect', 0.0)))
    hL = np.exp(-1j*v.get('hop_tilt', 0.0))
    ts, cs = [0.0], [float(((np.abs(R)**2 + np.abs(L)**2)*x).sum())]
    for t in range(T):
        if v.get('rect'):
            c, s = coin(t)
        r, l = c*R + 1j*s*L, 1j*s*R + c*L
        if ph is not None:
            r, l = r*ph, l*ph
        R, L = np.roll(r*hR, 1), np.roll(l*hL, -1)
        if (t + 1) % par['every'] == 0:
            d = np.abs(R)**2 + np.abs(L)**2
            ts.append(t + 1.0)
            cs.append(float((d*x).sum()/d.sum()))
    nerr = abs(float((np.abs(R)**2 + np.abs(L)**2).sum()) - 1)
    return np.array(ts), np.array(cs), nerr, q, dens


def accel(ts, xs):
    return 2*np.polyfit(ts, xs, 2)[0]
