"""T1: speed of massless packets and rest tick rate of massive packets against f (uniform f), rules A, B, C; the
2D dispersion of A; rule E at dispersion level; 1D wave-packet Shapiro delay through a cut of f = exp(-a/r)."""
import json
import math
import os
import time

import numpy as np

import c2lib as L
import thresholds as TH

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
OUT, DATA = [], {}
RULES = {'A': dict(p=2), 'B': dict(p=0), 'C': dict(p=1)}


def say(s=''):
    print(s, flush=True)
    OUT.append(s)


def uniform_runs():
    G = TH.VG
    N, steps = G['N'], G['steps']
    x = np.arange(N)
    say('== T1.1 uniform f: massless wave-packet speed (cells per step) and massive rest tick rate (rad per step) ==')
    say(f"   N = {N}, {steps} steps, k0 = {G['k0']}, sigma = {G['sigma']}, m = {G['m']}; needed: speed/f^2 and rate/(m f) within {TH.VG_TOL}")
    DATA['uniform'] = {}
    for name, kw in RULES.items():
        rows = []
        ok = True
        for f in TH.VG_F:
            p = kw['p']
            # massless
            th = L.theta_field(x, np.full(N, f), 0.0, 1.0, p)
            R, Lw = L.smooth_band_packet(N, 1500.0, G['sigma'], G['k0'], th[0], th[1], band=+1, trial=(1.0, 0.0))
            x0 = L.centroid(R, Lw, x)
            R, Lw = L.step1d(R, Lw, np.cos(th), np.sin(th), steps)
            n2 = float((np.abs(R)**2 + np.abs(Lw)**2).sum())
            v = (L.centroid(R, Lw, x) - x0)/steps
            # massive at rest
            th = L.theta_field(x, np.full(N, f), G['m'], 1.0, p)
            R, Lw = L.smooth_band_packet(N, 4096.0, G['sigma'], 0.0, th[0], th[1], band=+1, trial=(1.0, -1.0))
            R1, L1 = L.step1d(R, Lw, np.cos(th), np.sin(th), 2)
            w = -np.angle((np.conj(R)*R1 + np.conj(Lw)*L1).sum())/2
            R2, L2 = L.step1d(R1, L1, np.cos(th), np.sin(th), steps - 2)
            n2m = float((np.abs(R2)**2 + np.abs(L2)**2).sum())
            row = dict(f=f, v=v, v_over_f2=v/f**2, v_pred=float(L.vg1(G['k0'], 0.0, f, 1.0, p)) if not (p == 0 or f == 1.0) else 1.0,
                       tick=w, tick_over_mf=w/(G['m']*f), norm_dev=max(abs(n2 - 1), abs(n2m - 1)))
            rows.append(row)
            ok &= abs(row['v_over_f2'] - 1) <= TH.VG_TOL and abs(row['tick_over_mf'] - 1) <= TH.VG_TOL and row['norm_dev'] <= TH.NORM_TOL
            say(f"   {name}  f = {f:5.3f}: speed {v:.6f} (speed/f^2 = {v/f**2:.5f}, own dispersion {row['v_pred']:.6f}); tick {w:.6f} (tick/(m f) = {w/(G['m']*f):.6f}); |norm^2 - 1| = {row['norm_dev']:.1e}")
        say(f"   {name}: {'PASS' if ok else 'FAIL'} (speed ~ f^2 and tick ~ f)")
        DATA['uniform'][name] = dict(rows=rows, ok=bool(ok))


def disp2d():
    say('\n== T1.2 2D rule A, massless: speed / (2 f^2) per tick by direction (group velocity of the exact dispersion) ==')
    rows = []
    for f in (1.0, 0.99, 0.9, 0.5):
        c2 = 2*f**4 - 1
        for k in (0.05, 0.2):
            sp = []
            for ang in np.linspace(0, math.pi/2, 7):
                qx, qy, h = k*math.cos(ang), k*math.sin(ang), 1e-6
                W = lambda a, b: math.acos(L.cosW2d(a, b, c2))
                vx, vy = (W(qx + h, qy) - W(qx - h, qy))/(2*h), (W(qx, qy + h) - W(qx, qy - h))/(2*h)
                sp.append(math.hypot(vx, vy)/(2*f*f))
            rows.append(dict(f=f, k=k, min=min(sp), max=max(sp)))
            say(f"   f = {f:4.2f}, k = {k}: {min(sp):.5f} to {max(sp):.5f} over 0..90 deg")
    # massive rest frequency in 2D: phase per tick at k = 0 against 4 m f
    m, f = 0.02, 0.9
    W = L.bloch2d(0.0, 0.0, m*f, math.acos(f*f), 1)
    say(f"   massive, k = 0: phase per tick {math.acos(np.trace(W).real/2):.8f}, 4 m f = {4*m*f:.8f}")
    abl = []
    for ang in (0.2, 0.9, 1.4, -0.6):
        qx, qy = 0.05*math.cos(ang), 0.05*math.sin(ang)
        abl.append(math.acos(np.trace(L.bloch2d(qx, qy, 0, 0.3, 1, -1)).real/2)/(2*0.05*math.cos(0.3)))
    say(f"   ablation (sign by the stepped coordinate only), chi = 0.3, k = 0.05: phase/(2 k cos chi) = " + ', '.join(f'{a:.3f}' for a in abl) + ' by direction: anisotropic')
    DATA['disp2d'] = dict(rows=rows, ablation=abl)


def rule_E():
    say('\n== T1.3 rule E (left, wait, right; coin of Stefanak et al., recalled): dispersion level only ==')
    rows = []
    for rho in (1.0, 0.99, 0.9, 0.5):
        s = math.sqrt(max(0.0, 2*(1 - rho*rho)))
        C = np.array([[-rho*rho, rho*s, 1 - rho*rho], [rho*s, 2*rho*rho - 1, rho*s], [1 - rho*rho, rho*s, -rho*rho]])
        uni = float(np.abs(C@C.T - np.eye(3)).max())
        ks = np.array([0.0, 1e-4, 0.05])
        ph = []
        for k in ks:
            ev = np.linalg.eigvals(np.diag([np.exp(1j*k), 1.0, np.exp(-1j*k)])@C)
            ph.append(np.sort(np.angle(ev)))
        ph = np.array(ph)
        # speed = slope of the branches that leave the k = 0 crossing
        d = np.abs(np.exp(1j*ph[1]) - np.exp(1j*ph[0][np.argmin(np.abs(np.exp(1j*ph[1])[:, None] - np.exp(1j*ph[0])[None, :]), axis=1)]))/1e-4
        flat = float(np.min(np.abs(np.exp(1j*ph[2])[:, None] - np.exp(1j*ph[0])[None, :])))
        rows.append(dict(rho=rho, unitary_dev=uni, slopes=np.sort(d).tolist(), flat_band_dev=flat))
        say(f"   rho = {rho}: |C C^T - 1| = {uni:.1e}; branch slopes at k -> 0: " + ', '.join(f'{v:.4f}' for v in np.sort(d)) + f"; a k-independent eigenphase (flat band) to {flat:.1e}")
    say('   reading: the massless speed is rho (so rho = f^2 would do), but one third of the state space is a flat band (amplitude that never moves),')
    say('   and no mass term or position-dependent run was made.  Not tested further.')
    DATA['E'] = rows


def shapiro_1d(k0=None, sig=None, tag='shapiro1d', rules=(('vac', None), ('A', 2), ('B', 0), ('C', 1))):
    S = TH.SHAPIRO_1D
    N, a, b, X = S['N'], S['a'], S['b'], S['X']
    k0 = S['k0'] if k0 is None else k0
    sig = S['sigma'] if sig is None else sig
    x = np.arange(N)
    xm = N//2
    f = np.exp(-a/np.sqrt((x - xm)**2 + b*b))
    steps = int(2*X)
    h = math.hypot(X, b)
    ref1 = a*math.log((X + h)/(-X + h))                    # delay factor 1 (clock only); factor 2 is the target
    say(f"\n== T1.4 1D wave packet through f(x) = exp(-a/sqrt(x^2 + b^2)), a = {a}, b = {b}, path -{X:.0f}..+{X:.0f}, k0 = {k0}, {steps} steps ==")
    say(f"   lag of the packet centre behind the f = 1 run, divided by a ln((X+h)/(-X+h)) = {ref1:.4f} cells; needed {TH.SHAPIRO_TARGET} within {TH.SHAPIRO_TOL*100:.0f}%")
    DATA[tag] = {}
    base = None
    for name, p in rules:
        ff = np.ones(N) if p is None else f
        th = L.theta_field(x, ff, 0.0, 1.0, 2 if p is None else p)
        xs = int(xm - X)
        xs -= xs % 2
        R, Lw = L.smooth_band_packet(N, float(xs), sig, k0, th[xs], th[xs + 1], band=+1, trial=(1.0, 0.0))
        t0 = time.time()
        R, Lw = L.step1d(R, Lw, np.cos(th), np.sin(th), steps)
        n2 = float((np.abs(R)**2 + np.abs(Lw)**2).sum())
        c = L.centroid(R, Lw, x, window=8*sig)
        d = np.abs(R)**2 + np.abs(Lw)**2
        back = float(d[x < c - 8*math.sqrt(float((d*(x - c)**2).sum()))].sum())    # share more than 8 sigma behind the centre
        if name == 'vac':
            base = c
            say(f"   f = 1: centre moved {c - xs:.4f} cells in {steps} steps; |norm^2 - 1| = {abs(n2 - 1):.1e}")
            continue
        lag = base - c
        # own dispersion: lag = integral over time of (1 - v_g), ray started at xs
        xi, wi = np.polynomial.hermite.hermgauss(9)
        xr = float(xs) + math.sqrt(2)*sig*np.concatenate([[0.0], xi])     # centre ray, then a bundle over the packet density
        acc = np.zeros(len(xr))
        for _ in range(steps):
            fx = np.exp(-a/np.hypot(xr - xm, b))
            v = np.ones(len(xr)) if p == 0 else L.vg1(k0, 0.0, fx, 1.0, p)
            acc += 1 - v
            xr = xr + v
        own, ownp = float(acc[0]), float((wi*acc[1:]).sum()/wi.sum())
        ok = abs(lag/ref1/TH.SHAPIRO_TARGET - 1) <= TH.SHAPIRO_TOL and abs(n2 - 1) <= TH.NORM_TOL
        say(f"   {name}: lag {lag:.4f} cells -> factor {lag/ref1:.4f} (own dispersion at fixed k: centre ray {own/ref1:.4f}, bundle over the packet {ownp/ref1:.4f}); share more than 8 sigma behind {back:.2e}; "
            f"|norm^2 - 1| = {abs(n2 - 1):.1e}: {'PASS' if ok else 'FAIL'}  [{time.time() - t0:.0f} s]")
        DATA[tag][name] = dict(k0=k0, lag=lag, factor=lag/ref1, own=own/ref1, own_bundle=ownp/ref1, L_share=back, norm_dev=abs(n2 - 1), ok=bool(ok))


def posthoc():
    say('\n== T1.5 POST HOC (amendment A2): the same tests for rule A at smaller wavenumbers ==')
    G = TH.VG
    N, steps = G['N'], G['steps']
    x = np.arange(N)
    rows = []
    for k0 in (0.15, 0.1, 0.05, 0.025):
        f = 0.5
        th = L.theta_field(x, np.full(N, f), 0.0, 1.0, 2)
        sg = 150.0 if k0 >= 0.05 else 300.0
        R, Lw = L.smooth_band_packet(N, 3000.0, sg, k0, th[0], th[1], band=+1, trial=(1.0, 0.0))
        x0 = L.centroid(R, Lw, x, window=8*sg)
        R, Lw = L.step1d(R, Lw, np.cos(th), np.sin(th), steps)
        v = (L.centroid(R, Lw, x, window=8*sg) - x0)/steps
        rows.append(dict(k0=k0, v_over_f2=v/f**2, law=1 - k0*k0*(1 - f**4)/2))
        say(f"   uniform f = 0.5, k0 = {k0}: speed/f^2 = {v/f**2:.5f}; 1 - k^2 (1 - f^4)/2 = {1 - k0*k0*(1 - f**4)/2:.5f}")
    DATA['posthoc_speed'] = rows
    for k0 in (0.1, 0.05, 0.025):
        shapiro_1d(k0=k0, sig=30.0/k0 if k0 >= 0.05 else 600.0, tag=f'shapiro1d_posthoc_k{k0}', rules=(('vac', None), ('A', 2)))


if __name__ == '__main__':
    t0 = time.time()
    uniform_runs()
    disp2d()
    rule_E()
    shapiro_1d()
    posthoc()
    DATA['runtime_s'] = time.time() - t0
    say(f"\n(runtime {DATA['runtime_s']:.0f} s)")
    json.dump(DATA, open(os.path.join(RES, 't1.json'), 'w'), indent=1)
    open(os.path.join(RES, 't1.txt'), 'w').write('\n'.join(OUT) + '\n')
