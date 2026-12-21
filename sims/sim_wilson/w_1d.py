"""Plan W regressions in 1D along x (W1 band, W7 a-d).  tick1 = C C Sx C Sx C G2, coin angle m f(x); hop and gadget unslowed.
(a, b) basis of the x movers: a = (p1 + p2)/sqrt2 moves +1, b = (p1 - p2)/sqrt2 moves -1.  results/reg1d.txt, reg1d.json"""
import json, math, os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import w_prereg as P
import w_gadget as WG

HERE = os.path.dirname(os.path.abspath(__file__))
out, res, checks = [], {}, []


def say(s=''):
    print(s, flush=True)
    out.append(s)


def chk(name, ok):
    checks.append((name, bool(ok)))
    return 'as registered' if ok else 'NOT as registered'


# ------------------------------------------------------------------ band (W1) : 2D tick of w_gadget (rho sign: R = exp(+i rho sz) = rot(SZ, -rho))
def E2(kx, ky, th, rho):
    U = WG.tick(kx, ky, th, -rho)
    return abs(math.acos(max(-1.0, min(1.0, np.trace(U).real/2))))


def E1(k, th, rho):
    return E2(k, 0.0, th, rho)


say('== W1 band of the new tick ==')
h = 1e-3
rows = []
for th in (0.0, 0.003125, 0.0125, 0.05, 0.1):
    for rho in (0.0, P.RHO):
        e0 = E2(0, 0, th, rho)
        cx = math.sqrt(max(E2(h, 0, th, rho)**2 - e0**2, 0))/h
        cy = math.sqrt(max(E2(0, h, th, rho)**2 - e0**2, 0))/h
        n = 240
        ks = np.linspace(-math.pi, math.pi, n, endpoint=False)
        gap = min(E2(kx, ky, th, rho) for kx in ks if abs(kx) >= math.pi/4 for ky in ks[::2])
        pts = {nm: E2(a, b, th, rho) for nm, (a, b) in dict(X=(math.pi, 0), Y=(0, math.pi), M=(math.pi, math.pi), H=(math.pi/2, math.pi/2)).items()}
        rows.append(dict(th=th, rho=rho, e0=e0, cx=cx, cy=cy, gap=gap, **pts))
        say(f"   th {th:<8} rho {rho}: E(0) - 4 th = {e0 - 4*th:+.1e}; cx {cx:.6f} cy {cy:.6f} (cx/cy - 1 = {cx/cy - 1:+.2e}); smallest |E| for |kx| >= pi/4: {gap:.4f}; "
            + '  '.join(f'E({k}) {v:.4f}' for k, v in pts.items()))
res['band'] = rows
on = [r for r in rows if r['rho'] > 0]
say('   rest energy 4 th: ' + chk('W1 rest energy', all(abs(r['e0'] - 4*r['th']) <= 1e-12 for r in on))
    + ';  isotropy at th = 0 (<= 1e-5): ' + chk('W1 isotropy th=0', abs(on[0]['cx']/on[0]['cy'] - 1) <= 1e-5 and abs(on[0]['cx'] - 2) <= 1e-5)
    + ';  |cx/cy - 1| <= 1.0 th: ' + chk('W1 anisotropy <= th', all(abs(r['cx']/r['cy'] - 1) <= 1.0*r['th'] for r in on if r['th'] > 0))
    + ';  doubler gap >= 0.4 for th <= 0.05: ' + chk('W1 gap', all(r['gap'] >= 0.4 for r in on if r['th'] <= 0.05)))
say(f"   Y = (0, pi) stays degenerate with G: E(Y) - E(G) = " + ', '.join(f"{r['Y'] - r['e0']:+.1e}" for r in on) + '  (registered: NOT lifted by this design)')

# ------------------------------------------------------------------ W7a free fall by band derivatives
say('\n== W7a free fall of one walker along x: a/(g c^2) = f dE/df E\'\'(0) / 4 (c = 2) ==')
ff = {}
for m in (0.05, 0.0125, 0.003125):
    for rho in (0.0, P.RHO):
        d = 1e-4
        dEdf = (E1(0, m*(1 + d), rho) - E1(0, m*(1 - d), rho))/(2*d)
        hk = 0.08*m                 # first run used 2e-3: not converged at m = 0.003 (curvature scale k ~ 2 m)
        E2k = (E1(hk, m, rho) - 2*E1(0, m, rho) + E1(-hk, m, rho))/hk**2
        ff[(m, rho)] = dEdf*E2k/4
    say(f"   m {m}: rho 0: {ff[(m, 0.0)]:.6f}   rho {P.RHO}: {ff[(m, P.RHO)]:.6f}   difference {ff[(m, P.RHO)] - ff[(m, 0.0)]:+.5f}  (= {(ff[(m, P.RHO)] - ff[(m, 0.0)])/m:+.3f} m)")
res['freefall'] = {f'{m}_{rho}': v for (m, rho), v in ff.items()}
say('   |difference| <= 0.01 at m = 0.05, 0.0125: ' + chk('W7a free fall', all(abs(ff[(m, P.RHO)] - ff[(m, 0.0)]) <= 0.01 for m in (0.05, 0.0125))))

# ------------------------------------------------------------------ W7b composite: two walkers, relative coordinate r on a ring of M, total momentum K
def pair_tick(m, f, rho, K, Phi, M):
    I = sp.identity(M, format='csr', dtype=complex)
    j = np.arange(M)
    up = sp.csr_matrix((np.ones(M, complex), ((j + 1) % M, j)), shape=(M, M))     # r -> r + 1
    dn = up.T.tocsr()
    I2 = sp.identity(2, format='csr', dtype=complex)

    def coin(ang):                       # exp(-i ang sz) in the (a, b) basis = [[cos, -i sin], [-i sin, cos]]
        c = sp.csr_matrix(np.array([[math.cos(ang), -1j*math.sin(ang)], [-1j*math.sin(ang), math.cos(ang)]]))
        return sp.kron(sp.kron(c, c), I, format='csr')
    Pa, Pb = sp.csr_matrix(np.diag([1.0 + 0j, 0])), sp.csr_matrix(np.diag([0, 1.0 + 0j]))

    def move(w, comp, d):                # walker w (1 | 2), component comp moves d cells; r = x1 - x2, X = (x1 + x2)/2
        Pc, Po = (Pa, Pb) if comp == 'a' else (Pb, Pa)
        sh = (up if d > 0 else dn) if w == 1 else (dn if d > 0 else up)
        ph = np.exp(-0.5j*K*d)
        if w == 1:
            return sp.kron(sp.kron(Pc, I2), ph*sh, format='csr') + sp.kron(sp.kron(Po, I2), I, format='csr')
        return sp.kron(sp.kron(I2, Pc), ph*sh, format='csr') + sp.kron(sp.kron(I2, Po), I, format='csr')
    Sx = move(1, 'a', 1) @ move(1, 'b', -1) @ move(2, 'a', 1) @ move(2, 'b', -1)
    G = sp.identity(4*M, format='csr', dtype=complex)
    if rho != 0.0:
        R, Ri = coin(-rho), coin(rho)
        for d1, d2 in ((1, -1), (-1, 1)):          # g(-k) then g(k), rightmost first: R^-1, a moves d1, R, a moves d2
            G = move(1, 'a', d2) @ move(2, 'a', d2) @ R @ move(1, 'a', d1) @ move(2, 'a', d1) @ Ri @ G
    d = np.ones(4*M, complex)
    d[1*M + 0] = d[2*M + 0] = np.exp(1j*Phi)       # r = 0 (index 0), opposite movers (ab, ba)
    B = sp.diags(d)
    C = coin(m*f)
    return (C @ C @ Sx @ C @ Sx @ B @ C @ G).tocsc()


def bound(m, f, rho, K, Phi, M, guess=None):
    Wt = pair_tick(m, f, rho, K, Phi, M)
    if guess is None:
        ev, vec = np.linalg.eig(Wt.toarray())
        wgt = (np.abs(vec.reshape(4, M, -1)[:, [0, 1, 2, M - 2, M - 1], :])**2).sum((0, 1))
        E = -np.angle(ev)
        cand = np.where((E > 0.5*2*E1(0, m*f, rho)) & (E < 2*E1(0, m*f, rho) - 1e-6))[0]      # first run: (0, threshold) picked a particle-antiparticle state at E = 0
        i = cand[np.argmax(wgt[cand])]
        return float(E[i]), float(wgt[i])
    ev, vec = spl.eigs(Wt, k=1, sigma=np.exp(-1j*guess), tol=1e-13)
    v = vec[:, 0].reshape(4, M)
    tail = float((np.abs(v[:, M//2 - 2:M//2 + 2])**2).sum()/(np.abs(v)**2).sum())
    return float(-np.angle(ev[0])), tail


say('\n== W7b composite (two walkers, contact phase 0.6 per tick for opposite movers in the same cell, unslowed): R = a_pair / a_free ==')
Phi, m = 0.6, 0.05
comp = {}
for rho in (0.0, P.RHO):
    t = time.time()
    Eg, wg0 = bound(m, 1.0, rho, 0.0, Phi, 300)
    M = 3072
    E0, tail = bound(m, 1.0, rho, 0.0, Phi, M, Eg)
    d, hK = 2e-5, 0.001      # runs 1, 2 used 2e-3 and 0.02 / 0.008: energy shifts larger than the binding energy, eigs jumped to continuum states
    Ep, _ = bound(m, 1 + d, rho, 0.0, Phi, M, E0); Em, _ = bound(m, 1 - d, rho, 0.0, Phi, M, E0)
    Ek, _ = bound(m, 1.0, rho, hK, Phi, M, E0); Ek2, _ = bound(m, 1.0, rho, 2*hK, Phi, M, E0)
    c2a, c2b = 2*(Ek - E0)/hK**2, 2*(Ek2 - E0)/(2*hK)**2
    EKK = (4*c2a - c2b)/3                         # Richardson
    a_pair = (Ep - Em)/(2*d)*EKK
    e1 = E1(0, m, rho)
    hk1 = 0.08*m
    a_free = (E1(0, m*(1 + d), rho) - E1(0, m*(1 - d), rho))/(2*d)*(E1(hk1, m, rho) - 2*e1 + E1(-hk1, m, rho))/hk1**2
    comp[rho] = dict(E=E0, thr=2*e1, tail=tail, a_pair=a_pair, a_free=a_free, R=a_pair/a_free, weight=(Ep - Em)/(2*d)/E0, inertia=EKK*E0/4)
    say(f"   rho {rho}: E_b = {E0:.6f} (threshold 2 E(0) = {2*e1:.6f}, E_b/2E = {E0/(2*e1):.5f}); weight at the far side of the ring {tail:.1e}; "
        f"weight/energy f dE/df / E = {comp[rho]['weight']:.5f}; inertia E E_KK / c^2 = {comp[rho]['inertia']:.5f};  R = a_pair/a_free = {a_pair/a_free:.5f}   ({time.time() - t:.0f} s)")
res['composite'] = {str(k): v for k, v in comp.items()}
say(f"   |R(rho) - R(0)| = {abs(comp[P.RHO]['R'] - comp[0.0]['R']):.5f} (<= 0.01): " + chk('W7b composite R unchanged', abs(comp[P.RHO]['R'] - comp[0.0]['R']) <= 0.01)
    + f";  |R(rho) - 1| = {abs(comp[P.RHO]['R'] - 1):.5f} (<= 0.02): " + chk('W7b composite R = 1', abs(comp[P.RHO]['R'] - 1) <= 0.02))

# ------------------------------------------------------------------ 1D time stepper (one walker), position-dependent coin
def step1(p1, p2, th, rho, T):
    e, ec = np.exp(1j*rho), np.exp(-1j*rho)
    c1, c2 = np.exp(-1j*th), np.exp(1j*th)
    for _ in range(T):
        if rho != 0.0:
            for d1, d2 in ((1, -1), (-1, 1)):
                p1, p2 = p1*ec, p2*e
                a, b = p1 + p2, p1 - p2
                a = np.roll(a, d1)
                p1, p2 = 0.5*(a + b)*e, 0.5*(a - b)*ec
                a, b = p1 + p2, p1 - p2
                a = np.roll(a, d2)
                p1, p2 = 0.5*(a + b), 0.5*(a - b)
        for _s in range(2):
            p1, p2 = p1*c1, p2*c2
            a, b = np.roll(p1 + p2, 1), np.roll(p1 - p2, -1)
            p1, p2 = 0.5*(a + b), 0.5*(a - b)
        p1, p2 = p1*c1*c1, p2*c2*c2
    return p1, p2


say('\n== W7c gravimeter phase: one walker, two rest packets (sigma 40) at x1 = N/2 - 200, x2 = N/2 + 200, f = exp(-g (x - N/2)), g = 2e-5, m = 0.05, T = 400 ticks ==')
N, g, T, m = 2048, 2e-5, 400, 0.05
x = np.arange(N)
f = np.exp(-g*(x - N/2))
gr = {}
for rho in (0.0, P.RHO):
    phs = []
    for xc in (N/2 - 200, N/2 + 200):
        p1 = np.exp(-(x - xc)**2/(4*40.0**2)).astype(complex); p1 /= np.linalg.norm(p1)
        a1, a2 = step1(p1.copy(), np.zeros(N, complex), m*f, rho, T)
        r1, r2 = step1(p1.copy(), np.zeros(N, complex), m*np.ones(N), rho, T)
        ov = np.vdot(r1, a1) + np.vdot(r2, a2)
        phs.append((np.angle(ov), abs(ov), float(abs((np.abs(a1)**2 + np.abs(a2)**2).sum() - 1))))
    dphi = (phs[0][0] - phs[1][0])
    exp_ = -4*m*(f[N//2 - 200] - f[N//2 + 200])*T
    gr[rho] = dict(dphi=float(dphi), expected=float(exp_), vis=(phs[0][1], phs[1][1]), nerr=max(phs[0][2], phs[1][2]))
    say(f"   rho {rho}: relative phase {dphi:+.6f} rad; -4 m (f1 - f2) T = {exp_:+.6f}; ratio {dphi/exp_:.5f}; overlaps with the f = 1 packets {phs[0][1]:.5f}, {phs[1][1]:.5f}; norm error {gr[rho]['nerr']:.1e}")
res['gravimeter'] = {str(k): v for k, v in gr.items()}
say('   within 1 % of the expected phase at both rho: ' + chk('W7c gravimeter phase', all(abs(v['dphi']/v['expected'] - 1) <= 0.01 for v in gr.values()))
    + f";  phase(rho)/phase(0) - 1 = {gr[P.RHO]['dphi']/gr[0.0]['dphi'] - 1:+.2e} (<= 0.005): " + chk('W7c gravimeter unchanged', abs(gr[P.RHO]['dphi']/gr[0.0]['dphi'] - 1) <= 0.005))

say('\n== W7d no signalling ==')
# (i) two walkers, entangled over two bins each; Alice's local unitary on walker 1; Bob's marginal of walker 2
Nn, Tn = 48, 6
rng = np.random.default_rng(7)


def U1(rho, th):
    cols = []
    for i in range(2*Nn):
        v = np.zeros(2*Nn, complex); v[i] = 1
        a, b = step1(v[:Nn].copy(), v[Nn:].copy(), th*np.ones(Nn), rho, Tn)
        cols.append(np.concatenate([a, b]))
    return np.array(cols).T


def bump(c):
    v = np.zeros(2*Nn, complex); v[:Nn] = np.exp(-(np.arange(Nn) - c)**2/8.0); return v/np.linalg.norm(v)


worst_sig = 0.0
for rho in (0.0, P.RHO):
    U = U1(rho, 0.05)
    assert np.abs(U.conj().T @ U - np.eye(2*Nn)).max() < 1e-12
    psi = (np.outer(bump(10), bump(10)) + np.outer(bump(34), bump(34)))/math.sqrt(2)     # psi[i1, i2]
    Aop = np.eye(2*Nn, dtype=complex)                                                     # Alice: random unitary on cells 6..14 of walker 1 (both components)
    idx = np.concatenate([np.arange(6, 15), Nn + np.arange(6, 15)])
    Q, _ = np.linalg.qr(rng.normal(size=(18, 18)) + 1j*rng.normal(size=(18, 18)))
    Aop[np.ix_(idx, idx)] = Q
    margs = []
    for A in (np.eye(2*Nn), Aop):
        out_ = U @ (A @ psi) @ U.T
        pb = (np.abs(out_)**2).sum(0)
        margs.append(pb[:Nn] + pb[Nn:])
    dsig = float(np.abs(margs[0] - margs[1]).max())
    worst_sig = max(worst_sig, dsig) if rho else worst_sig
    say(f"   two walkers, rho {rho}: largest change of Bob's position marginal when Alice applies a random local unitary: {dsig:.1e}")
res['nosig'] = worst_sig
say('   <= 1e-12 with the gadget on: ' + chk('W7d no signalling', worst_sig <= 1e-12))
# (ii) the walk's own causal cone (post-registration addition, reported, not a registered comparison)
for rho in (0.0, P.RHO):
    Nc = 64
    v = np.zeros(Nc, complex); v[Nc//2] = 1
    reach = 0
    for comp_ in (0, 1):
        a, b = step1(v.copy() if comp_ == 0 else np.zeros(Nc, complex), np.zeros(Nc, complex) if comp_ == 0 else v.copy(), 0.05*np.ones(Nc), rho, 1)
        sup = np.nonzero(np.abs(a)**2 + np.abs(b)**2 > 1e-30)[0]
        reach = max(reach, int(np.abs(sup - Nc//2).max()))
    p1 = np.exp(-(np.arange(1024) - 512)**2/(4*8.0**2)).astype(complex); p1 /= np.linalg.norm(p1)
    a, b = step1(p1, np.zeros(1024, complex), 0.0*np.ones(1024), rho, 100)
    dens = np.abs(a)**2 + np.abs(b)**2
    outside = float(dens[np.abs(np.arange(1024) - 512) > 200 + 48].sum())
    res[f'cone_{rho}'] = dict(reach=reach, outside=outside)
    say(f"   rho {rho}: one tick moves amplitude by at most {reach} cells (c = 2 cells per tick); massless packet (sigma 8) after 100 ticks: probability beyond 2 t + 6 sigma = {outside:.1e}")

res['checks'] = [dict(label=l, as_registered=o) for l, o in checks]
say(f"\nreg1d: {sum(o for _l, o in checks)} of {len(checks)} registered comparisons as registered; not: " + ('; '.join(l for l, o in checks if not o) or 'none'))
open(os.path.join(HERE, 'results', 'reg1d.txt'), 'w').write('\n'.join(out) + '\n')
json.dump(res, open(os.path.join(HERE, 'results', 'reg1d.json'), 'w'), indent=1, default=float)
