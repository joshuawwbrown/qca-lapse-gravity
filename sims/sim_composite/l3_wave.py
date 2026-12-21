"""L5: one wave cross-check in the coin world.  Two walkers on a ring in U = U_off + g (x - N/2), opposite-mover contact
phase phi f^n; the bound pair's fall against the band-derivative prediction.  Writes results/l3.txt, l3.json."""
import ctypes
import math
import os

import numpy as np

import l_pair as P
import l_thresholds as TH
from l_common import Report, HERE

R = Report('l3')
say = R.say
C = TH.L5
N, T, g, m, phi, sX, M, win, every = C['N'], C['T'], C['g'], C['m'], C['phi'], C['sigma_X'], C['M_rel'], C['window'], C['every']
f0, J0 = math.exp(-TH.U_OFF), C['M_rel']//2
LIB = ctypes.CDLL(os.path.join(HERE, 'libpair.so'))
DP = ctypes.POINTER(ctypes.c_double)
LIB.evolve_opp.restype = None
LIB.evolve_opp.argtypes = [DP, DP, ctypes.c_long, ctypes.c_long, DP, DP, DP, DP]
ptr = lambda a: a.ctypes.data_as(DP)


def band_prediction(n):
    """a / g = < dE/dln f (K) x d2E/dK2 (K) > over the packet's K density (amplitude std 1/(2 sigma_X)); E(K; f) fitted even in K"""
    p = P.Pair(lambda K, ff, ph: P.W_even(m, ff, 'coin', K, ph*ff**n, 'opp', M), 2, P.score_even(M), f0, phi, m, 2*m*f0)
    sK = 0.5/sX
    Ks = sK*np.arange(0, 4.01, 0.5)
    co = []
    for f in (f0*math.exp(-TH.DL), f0, f0*math.exp(TH.DL)):
        E = np.array([p.E(K, f) if (K, f) != (0.0, f0) else p.E0 for K in Ks])
        co.append(np.linalg.lstsq(np.stack([Ks**0, Ks**2, Ks**4, Ks**6], 1), E, rcond=None)[0])
    co = np.array(co)
    Kq = np.linspace(-4*sK, 4*sK, 161)
    w = np.exp(-Kq**2/(2*sK*sK))
    w /= w.sum()
    Epp = lambda c: 2*c[1] + 12*c[2]*Kq**2 + 30*c[3]*Kq**4
    Ev = lambda c: c[0] + c[1]*Kq**2 + c[2]*Kq**4 + c[3]*Kq**6
    wt = (Ev(co[2]) - Ev(co[0]))/(2*TH.DL)
    return float((w*wt*Epp(co[1])).sum()), float(wt[80]*Epp(co[1])[80]), p


def wave(n, v0, grav=True):
    x = np.arange(N)
    f = np.exp(-(TH.U_OFF + (g if grav else 0.0)*(x - N/2)))
    th = m*f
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

    def measure():
        d = (np.abs(psi[:, ::2, ::2])**2).sum(0)
        dw = np.where(inwin, d, 0.0)
        return float((dw*X).sum()/dw.sum()), float(d.sum()), float(dw.sum())
    ts, cs = [0.0], [measure()[0]]
    for i in range(T//every):
        LIB.evolve_opp(ptr(psi.view(np.float64)), ptr(buf.view(np.float64)), N, every, ptr(c), ptr(s), ptr(phr), ptr(phi_))
        ts.append((i + 1.0)*every)
        cs.append(measure()[0])
    _c, tot, inw = measure()
    return np.array(ts), np.array(cs), inw/tot, abs(tot - 1)


accel = lambda ts, xs: 2*np.polyfit(ts, xs, 2)[0]
fr = P.free_band(m, f0, 'coin', TH.DL)
say(f"== L5 wave cross-check, coin world: N = {N}, m = {m}, phi = {phi}, U = {TH.U_OFF} + g (x - N/2), g = {g:g}, T = {T}, centre-of-mass packet sigma = {sX:.0f} ==")
say(f"   free walker (band): a/g = {fr['a']:.5f}")
rows = []
for n in C['powers']:
    a_band, a_K0, p = band_prediction(n)
    v0 = p.v0.reshape(4, M)
    ts, cs, share, nerr = wave(n, v0)
    _t, c0, _s, _n = wave(n, v0, grav=False)
    a_w = accel(ts, cs - c0)/g
    rows.append(dict(n=n, a_wave=a_w, a_wave_raw=accel(ts, cs)/g, a_band=a_band, a_band_K0=a_K0, rel=a_w/a_band - 1, R_wave=a_w/fr['a'], R_band_K0=a_K0/fr['a'], R_band=a_band/fr['a'],
                     bound_share=share, norm=nerr, t=ts.tolist(), fall=(cs - c0).tolist()))
    say(f"   n = {n}: a_wave/g = {a_w:.5f} (raw {rows[-1]['a_wave_raw']:.5f});  band, packet-averaged {a_band:.5f} (at K = 0: {a_K0:.5f});  wave/band - 1 = {a_w/a_band - 1:+.1e};  "
        f"R_wave = {a_w/fr['a']:.5f}, R_band = {a_band/fr['a']:.5f};  bound share {share:.6f}, |norm^2 - 1| = {nerr:.0e}")
R.data['rows'], R.data['a_free'] = rows, fr['a']
worst = max(abs(r['rel']) for r in rows)
say(f"\n   wave against band derivatives: largest |ratio - 1| = {worst:.1e} (<= {TH.L5_TOL:g}): {R.check('L5 wave = band derivatives', worst <= TH.L5_TOL, 'mine')}")
say(f"   smallest bound share {min(r['bound_share'] for r in rows):.6f} (>= {TH.L5_BOUND_MIN}): {R.check('L5 pair stays bound', min(r['bound_share'] for r in rows) >= TH.L5_BOUND_MIN, 'mine')};  "
    f"largest |norm^2 - 1| = {max(r['norm'] for r in rows):.0e} (<= {TH.L5_NORM_MAX:g}): {R.check('L5 norm', max(r['norm'] for r in rows) <= TH.L5_NORM_MAX, 'mine')}")
R.close()
