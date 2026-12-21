"""POST-HOC additions to M2 (designed after the registered runs were seen; reported separately in results/m2.txt).
 JOBS       sector runs (same geometry and readings as the registered ones) for rule 'W' (wide splice) and a longer taper.
 core scan  one column start, wave running ALONG the columns (uniform across them, Gaussian along them): no phase step at all
            (Burgers vector perpendicular to the wave vector), so what leaves the uniform mode is the core's own scattering.
            Reaches q = 0.025 cheaply.   Usage: m2_posthoc.py scan <worker>"""
import json
import math
import os
import sys
import time

import numpy as np

import m_mesh as M
import m_thresholds as TH

JOBS = [('GEO', TH.C_MAIN, q, 0.0, 'golden', r) for q in TH.Q_MASSLESS for r in ('W8', 'W16', 'W16r', 'W32r')]
JOBS += [('GEO', TH.C_MAIN, q, TH.MASSIVE_TH, 'golden', r) for q in (0.46, 0.23) for r in ('W16', 'W16r')]
JOBS += [('GEO', TH.C_MAIN, q, 0.0, 'golden', 'T96') for q in (0.8, 0.4)]
JOBS += [('GEO2', TH.C_BIG, 0.1, 0.0, 'golden', r) for r in ('Y', 'W16r')] + [('GEO2', TH.C_BIG, 0.2, 0.0, 'golden', 'Y')]

SCAN_RULES = ('reflect', 'Y', 'T24', 'W16', 'W16r')
SCAN_Q = (0.4, 0.2, 0.1, 0.05, 0.025)


def core_scan(rule, q):
    lam = 2*math.pi/q
    NB = max(128, int(2**math.ceil(math.log2(4*lam))))
    sy = 3.0/q
    NY = 4*int(math.ceil(4*sy))
    mesh = M.build(2.0/NY, 'wall', dict(NY=NY, NB=NB, SEC=(0, NB)))
    assert mesh['nd'] == 1
    ra = M.rule_arrays(mesh, rule)
    N, off, tot = mesh['N'], mesh['off'], mesh['tot']
    yy = np.repeat(np.arange(NY), N)
    g = np.exp(-((yy - NY/4)**2)/(4*sy*sy) + 1j*q*yy)
    g /= math.sqrt(2*(np.abs(g)**2).sum())
    p1, p2 = g.astype(complex), 1j*g                                           # pure up-mover: a = p1 - i p2, b = 0
    T = NY//4
    M.step(mesh, ra, p1, p2, 0.0, T)
    norm = float((np.abs(p1)**2 + np.abs(p2)**2).sum())
    m1, m2 = np.add.reduceat(p1, off[:-1])/N, np.add.reduceat(p2, off[:-1])/N
    P_coh = float((N*(np.abs(m1)**2 + np.abs(m2)**2)).sum())
    s1, s2 = p1 - m1[yy], p2 - m2[yy]                                          # scattered part
    below = float((np.abs(p1[:off[NY//2]])**2 + np.abs(p2[:off[NY//2]])**2).sum())
    tr = out = neg = 0.0
    for lo, hi in ((0, NY//2), (NY//2, NY)):                                   # the two regular blocks
        n = int(N[lo])
        b1, b2 = s1[off[lo]:off[hi]].reshape(hi - lo, n).T, s2[off[lo]:off[hi]].reshape(hi - lo, n).T
        qx, qy = 2*np.pi*np.fft.fftfreq(n)[:, None], 2*np.pi*np.fft.fftfreq(hi - lo)[None, :]
        F1, F2 = np.fft.fft2(b1)/math.sqrt(b1.size), np.fft.fft2(b2)/math.sqrt(b1.size)
        Q1, Q2, W = M.band_proj(F1, F2, qx, qy, 0.0)
        Sp = np.abs(Q1)**2 + np.abs(Q2)**2
        Sm = np.abs(F1 - Q1)**2 + np.abs(F2 - Q2)**2
        h = 1e-4
        gx = (M.W_only(qx + h, qy, 0.0) - M.W_only(qx - h, qy, 0.0))/(2*h)
        gy = (M.W_only(qx, qy + h, 0.0) - M.W_only(qx, qy - h, 0.0))/(2*h)
        gn = np.hypot(gx, gy)
        uy = np.where(gn > 1e-6, gy/np.where(gn > 1e-6, gn, 1), 0.0)
        tr += float((Sp*(1 - uy) + Sm*(1 + uy)).sum())
        QX, QY = np.broadcast_arrays(np.abs(qx), np.abs(qy))
        gamma = (QX < math.pi/4) & (QY < math.pi/4)
        out += float((Sp[~gamma].sum() + Sm.sum()))
        neg += float(Sm.sum())
    P_sc = 1 - P_coh
    return dict(rule=rule, q=q, NB=NB, NY=NY, T=T, sy=sy, norm_err=abs(norm - 1), P_sc=P_sc, sigma_tot=P_sc*NB, sigma_tr=tr*NB,
                out_of_valley=out/max(P_sc, 1e-300), below=below, tot=tot)


if __name__ == '__main__':
    w = int(sys.argv[2])
    OUT = os.path.join(M.HERE, 'results', 'm2_scan')
    os.makedirs(OUT, exist_ok=True)
    todo = sorted([(r, q) for r in SCAN_RULES for q in SCAN_Q], key=lambda rq: rq[1])[w::2]
    for rule, q in todo:
        fn = os.path.join(OUT, f'{rule}_q{q:g}.json')
        if os.path.exists(fn):
            continue
        t0 = time.time()
        r = core_scan(rule, q)
        r['runtime_s'] = time.time() - t0
        json.dump(r, open(fn, 'w'), indent=1, default=float)
        print(f"{rule:8s} q {q:5.3f}: mesh {r['NB']} x {r['NY']}, sigma_tot {r['sigma_tot']:.4f}, sigma_tr {r['sigma_tr']:.4f}, out of the Gamma valley {r['out_of_valley']:.3f}, "
              f"below the start row {r['below']:.2e}, |norm-1| {r['norm_err']:.1e}, {r['runtime_s']:.0f} s", flush=True)
