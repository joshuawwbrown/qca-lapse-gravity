"""K4: does a bound pair fall like a free packet?  Two walkers in 1D, contact phase phi f^n per tick when they share a
cell, in two worlds: 'A' (rule A: coin m f, hop f^2) and 'coin' (coin m f, hop unslowed).
Reference for every wave run: the composite's own eikonal, from the exact two-body bound band E_b(K; f) of the uniform
system (two-step operator in the relative coordinate at total momentum K, diagonalised).
Writes results/k4.txt, k4.json."""
import ctypes
import math
import os

import numpy as np

import k_thresholds as TH
import k_walk as W
from k_common import Report, HERE

R = Report('k4')
say = R.say
P = TH.K4
N, T, g, m, phi, sX, U_off, M, win = P['N'], P['T'], P['g'], P['m'], P['phi'], P['sigma_X'], P['U_off'], P['M_rel'], P['window']
# CORRECTED AFTER THE FIRST RUNS (results/k4_firstrun_broken.txt, k4_firstrun.txt, k4_secondrun_masked.txt); thresholds unchanged:
#  1. rel_step rolled the wrong axis when applied to the identity (two-step matrix not unitary, wrong bound state): fixed.
#  2. registered T = 3000, g = 2e-6: the centre-of-mass packet (inertial mass 0.40 to 0.45, sigma_K = 0.0125) spreads to sigma ~ 100 cells by
#     t = 3000 and wraps round the 512-cell ring; the wave followed the eikonal to 6e-4 up to t = 1000 and not after.  An absorbing mask
#     (second run) cut the spreading packet's tails and made it worse; it is off.  Now T = 1000 with g = 2e-5 (same fall, ~10 cells).
T, g = 1000, 2e-5
LIB = ctypes.CDLL(os.path.join(HERE, 'libtwobody.so'))
DP = ctypes.POINTER(ctypes.c_double)
LIB.evolve2.restype = None
LIB.evolve2.argtypes = [DP, DP, ctypes.c_long, ctypes.c_long, DP, DP, DP, DP]
ptr = lambda a: a.ctypes.data_as(DP)
f0 = math.exp(-U_off)
J0 = M//2                                                   # index of r = 0; r = 2 (j - J0)


def angles(f, world):
    chi = math.acos(min(1.0, f*f)) if world == 'A' else 0.0
    return m*f + chi, m*f - chi                             # even cells, odd cells


def rel_step(ph, th, K, cph):
    c, s = math.cos(th), math.sin(th)
    a0, a2 = c*ph[0] + 1j*s*ph[2], 1j*s*ph[0] + c*ph[2]
    a1, a3 = c*ph[1] + 1j*s*ph[3], 1j*s*ph[1] + c*ph[3]
    b = np.stack([c*a0 + 1j*s*a1, 1j*s*a0 + c*a1, c*a2 + 1j*s*a3, 1j*s*a2 + c*a3])
    b[:, J0] *= cph
    return np.stack([np.exp(-1j*K)*b[0], np.roll(b[1], 1, axis=0), np.roll(b[2], -1, axis=0), np.exp(1j*K)*b[3]])


def bound(K, f, world, n, ref=None):
    """bound state of the uniform system: (energy per step, vector [4, M]); picked by weight at r = 0 in the gap, or by overlap with ref"""
    the, tho = angles(f, world)
    cph = np.exp(1j*phi*f**n)
    I = np.eye(4*M, dtype=complex).reshape(4, M, 4*M)
    W2 = rel_step(rel_step(I, the, K, cph), tho, K, cph).reshape(4*M, 4*M)
    lam, vec = np.linalg.eig(W2)
    ang = -np.angle(lam)                                    # two-step phase = 2 E
    if ref is None:
        gap = (ang > 0.05) & (ang < 4*m*f - 1e-6)
        w0 = (np.abs(vec.reshape(4, M, 4*M)[:, J0, :])**2).sum(0)/(np.abs(vec)**2).sum(0)
        i = int(np.argmax(np.where(gap, w0, -1)))
    else:
        i = int(np.argmax(np.abs(ref.conj().reshape(-1)@vec)/np.sqrt((np.abs(vec)**2).sum(0))))
    v = vec[:, i].reshape(4, M)
    return ang[i]/2, v/np.sqrt((np.abs(v)**2).sum())


def band_table(world, n):
    h, df = 0.5/sX, 1e-3
    Ks, fs = h*np.arange(5), np.array([f0 - df, f0, f0 + df])
    E0, v0 = bound(0.0, f0, world, n)
    E = np.zeros((3, 5))
    for a, f in enumerate(fs):
        for b, K in enumerate(Ks):
            E[a, b] = bound(K, f, world, n, ref=v0)[0]
    Em = bound(-Ks[2], f0, world, n, ref=v0)[0]
    coef = np.array([np.linalg.lstsq(np.stack([Ks**0, Ks**2, Ks**4], 1), E[a], rcond=None)[0] for a in range(3)])   # [f index, power]
    # quadratic in (f - f0) through the three f values, per power of K
    c0, c1, c2 = coef[1], (coef[2] - coef[0])/(2*df), (coef[2] - 2*coef[1] + coef[0])/(df*df)
    H = lambda X, K: sum((c0[j] + c1[j]*(fX - f0) + 0.5*c2[j]*(fX - f0)**2)*K**(2*j) for j in range(3) for fX in [np.exp(-(U_off + g*(X - N/2)))])
    return E0, v0, H, abs(Em - E[1, 2]), float(np.abs(v0[:, J0])**2 @ np.ones(4))


def eik_composite(H, ts):
    K = np.linspace(-4, 4, 41)*0.5/sX
    w = np.exp(-K**2/(2*(0.5/sX)**2))
    w /= w.sum()
    X = np.full(K.shape, N/2.0)
    dK, dX, dt = 1e-5, 0.5, 4.0
    rhs = lambda X, K: ((H(X, K + dK) - H(X, K - dK))/(2*dK), -(H(X + dX, K) - H(X - dX, K))/(2*dX))
    out, t = [float((w*X).sum())], 0.0
    for tt in ts[1:]:
        while t < tt - 1e-9:
            a1, b1 = rhs(X, K)
            a2, b2 = rhs(X + 0.5*dt*a1, K + 0.5*dt*b1)
            a3, b3 = rhs(X + 0.5*dt*a2, K + 0.5*dt*b2)
            a4, b4 = rhs(X + dt*a3, K + dt*b3)
            X, K = X + dt*(a1 + 2*a2 + 2*a3 + a4)/6, K + dt*(b1 + 2*b2 + 2*b3 + b4)/6
            t += dt
        out.append(float((w*X).sum()))
    return np.array(out)


def wave(world, n, v0, grav=True, absorb=False):
    x = np.arange(N)
    f = np.exp(-(U_off + (g if grav else 0.0)*(x - N/2)))
    chi = np.arccos(np.clip(f*f, -1, 1)) if world == 'A' else 0.0
    th = m*f + np.where(x % 2 == 0, 1.0, -1.0)*chi
    c, s = np.ascontiguousarray(np.cos(th)), np.ascontiguousarray(np.sin(th))
    ph = np.exp(1j*phi*f**n)
    phr, phi_ = np.ascontiguousarray(ph.real), np.ascontiguousarray(ph.imag)
    psi = np.zeros((4, N, N), complex)
    xe = np.arange(0, N, 2)
    X = 0.5*(xe[:, None] + xe[None, :])
    r = xe[:, None] - xe[None, :]
    j = r//2 + J0
    ok = (j >= 0) & (j < M)
    G = np.exp(-(X - N/2)**2/(4*sX*sX))
    for k in range(4):
        psi[k, ::2, ::2] = np.where(ok, G*v0[k][np.clip(j, 0, M - 1)], 0.0)
    psi /= math.sqrt((np.abs(psi)**2).sum())
    buf = np.zeros_like(psi)
    inwin = np.abs(r) <= win
    keep = (np.abs(r) <= win + 20) & (np.abs(X - N/2) <= 200)
    absorbed = 0.0

    def measure():
        d = (np.abs(psi[:, ::2, ::2])**2).sum(0)
        dw = np.where(inwin, d, 0.0)
        return float((dw*X).sum()/dw.sum()), float(d.sum())
    ts, cs = [0.0], [measure()[0]]
    for i in range(T//P['every']):
        LIB.evolve2(ptr(psi.view(np.float64)), ptr(buf.view(np.float64)), N, P['every'], ptr(c), ptr(s), ptr(phr), ptr(phi_))
        if absorb:                                          # CORRECTED AFTER FIRST RUN: remove the unbound share before it wraps round the ring
            d = (np.abs(psi[:, ::2, ::2])**2).sum(0)
            absorbed += float(np.where(keep, 0.0, d).sum())
            psi[:, ::2, ::2] *= keep
        ts.append((i + 1.0)*P['every'])
        cs.append(measure()[0])
    tot = measure()[1]
    d = (np.abs(psi[:, ::2, ::2])**2).sum(0)
    share = 1 - absorbed if absorb else float(np.where(inwin, d, 0.0).sum()/tot)
    return np.array(ts), np.array(cs), share, abs(tot + absorbed - 1)



say(f"== K4 two walkers, N = {N}, m = {m}, contact phase phi f^n with phi = {phi}, U = {U_off} + g (x - N/2), g = {g:g}, T = {T}; centre-of-mass packet sigma = {sX:.0f} ==")
say("   CORRECTED AFTER THE FIRST RUNS: T = 1000, g = 2e-5 in place of the registered 3000, 2e-6 (packet wrapped round the ring), and a matrix bug; logs kept, thresholds unchanged")
par1 = dict(U_off=U_off, g=g, x0=N/2, T=T, every=P['every'])
rows = {}
for world in ('A', 'coin'):
    te, xe = W.eikonal_bundle(m, par1, dict(clock=True, hop=(world == 'A')), np.array([0.0]), np.array([1.0]))
    a_free = W.accel(te, xe)/g
    say(f"\n   world '{world}' ({'coin m f, hop f^2' if world == 'A' else 'coin m f, hop unslowed'}): free packet of mass m at rest, eikonal a / g = {a_free:.5f}")
    for n in (0, 1, 2):
        E0, v0, H, sym, w0 = band_table(world, n)
        B = 2*m*f0 - E0
        beta = B/E0
        ts, cs, share, nerr = wave(world, n, v0)
        _t, c0, _s, _n = wave(world, n, v0, grav=False)
        a_w = W.accel(ts, cs - c0)/g                        # gravity-off run subtracted (removes any drift of the prepared packet)
        a_raw = W.accel(ts, cs)/g
        a_e = W.accel(ts, eik_composite(H, ts))/g
        dK = 1e-3
        M_in = dK*dK/(H(N/2, dK) - 2*H(N/2, 0.0) + H(N/2, -dK))        # inertial mass of the pair, 1 / (d^2 E_b / dK^2)
        F = -(H(N/2 + 0.5, 0.0) - H(N/2 - 0.5, 0.0))/g                 # force on the pair / g  ("weight")
        rows[(world, n)] = dict(world=world, n=n, E_b=E0, B=B, beta=beta, a_wave=a_w, a_wave_raw=a_raw, a_eik=a_e, rel=a_w/a_e - 1, R=a_w/a_free, R_eik=a_e/a_free,
                                bound_share=share, norm=nerr, a_free=a_free, band_symmetry=sym, weight_r0=w0, M_inertial=M_in, weight=F)
        say(f"      n = {n}: E_b = {E0:.6f} per tick (two free: {2*m*f0:.6f}), beta = {beta:.5f};  a_wave / g = {a_w:.5f} (raw {a_raw:.5f}), composite eikonal {a_e:.5f}, "
            f"wave / eikonal - 1 = {a_w/a_e - 1:+.1e};  R = a / a_free = {a_w/a_free:.5f};  share within |r| <= 100 at the end {share:.6f}, |norm^2 - 1| = {nerr:.0e}, |E_b(K) - E_b(-K)| = {sym:.0e}")
        say(f"             parts of the eikonal: weight (force / g) = {F:.5f}, inertial mass 1 / E_b'' = {M_in:.5f}, energy E_b = {E0:.5f};  inertia / energy = {M_in/E0:.4f}, weight / energy = {F/E0:.4f}")
R.data['rows'] = [dict(v) for v in rows.values()]

say("\n== registered comparisons ==")
worst = max(abs(v['rel']) for v in rows.values())
say(f"   wave against the composite's own eikonal, six runs: largest |ratio - 1| = {worst:.1e} (registered <= 2e-3): {R.check('K4 wave = composite eikonal', worst <= TH.K4_EIK_TOL, 'mine')}")
bs, ne = min(v['bound_share'] for v in rows.values()), max(v['norm'] for v in rows.values())
say(f"   smallest bound share {bs:.6f} (>= 0.99): {R.check('K4 pair stays bound', bs >= TH.K4_BOUND_MIN, 'mine')};  largest |norm^2 - 1| = {ne:.0e} (<= 1e-10): {R.check('K4 norm', ne <= TH.K4_NORM_MAX, 'mine')}")
summ = {}
for world, uni in (('A', 2), ('coin', 0)):
    r = {n: rows[(world, n)] for n in (0, 1, 2)}
    say(f"   world '{world}':")
    say(f"      plan: phase scaled by f (n = 1) -> R = 1.000 +- 0.01: R_1 = {r[1]['R']:.4f}: {R.check(f'K4 plan: f-scaled composite falls like a free packet, world {world}', abs(r[1]['R'] - TH.K4_PLAN_R1[0]) <= TH.K4_PLAN_R1[1])}")
    ex = (r[0]['R']/r[1]['R'] - 1)/r[1]['beta']
    say(f"      plan: unscaled -> excess over the f-scaled pair = binding fraction: (R_0 / R_1 - 1) / beta = {ex:.3f} (1 within 25%): {R.check(f'K4 plan: unscaled excess = beta, world {world}', abs(ex - TH.K4_PLAN_EXCESS[0]) <= TH.K4_PLAN_EXCESS[1])}")
    say(f"      mine: universal at n = {uni}: R_{uni} = {r[uni]['R']:.4f} (1.00 +- 0.02): {R.check(f'K4 mine: universal power n = {uni}, world {world}', abs(r[uni]['R'] - TH.K4_UNIVERSAL[0]) <= TH.K4_UNIVERSAL[1], 'mine')}")
    sl = {}
    for n in (0, 1, 2):
        if n == uni:
            continue
        sl[n] = (r[n]['R']/r[uni]['R'] - 1)/r[uni]['beta']
        want = TH.K4_MINE[world][n]
        say(f"      mine: (R_{n} / R_{uni} - 1) / beta = {sl[n]:+.3f} (registered {want:+.1f} within 25%): {R.check(f'K4 mine: slope n = {n}, world {world}', abs(sl[n]/want - 1) <= TH.K4_MINE_TOL, 'mine')}")
    summ[world] = dict(R={n: r[n]['R'] for n in r}, beta={n: r[n]['beta'] for n in r}, plan_excess=ex, slopes=sl)
say("\n== reading (written after the runs) ==")
for world in ('A', 'coin'):
    r = {n: rows[(world, n)] for n in (0, 1, 2)}
    two_free = 2*m*f0*g/ (r[0]['a_free']*g)                 # two free packets: weight 2 m f0 over a_free / g
    say(f"   world '{world}': R = " + ', '.join(f"{r[n]['R']:.3f} (n = {n})" for n in r) + ";  inertia / energy = " + ', '.join(f"{r[n]['M_inertial']/r[n]['E_b']:.3f}" for n in r)
        + f";  inertia of the pair / inertia of two free packets = {r[0]['M_inertial']/two_free:.3f}")
say("   No power of f makes the pair fall like a free packet, and the reason is not the gravity rule: with gravity off, the pair's inertia is that of two free")
say("   packets or more, not its energy (E = M fails by 10 to 30% for a pair bound 8 to 12%).  A phase applied 'per tick when two packets share a cell' is an")
say("   instantaneous lab-frame bond; its binding energy lowers the clock rate (and so the weight) but not the inertia.  The plan's expectation (and mine) assumed")
say("   binding energy that counts as mass.  Composite free fall therefore stays open: it needs binding carried by packets that obey the same hop and clock rule.")
R.data['summary'] = summ
R.close()
