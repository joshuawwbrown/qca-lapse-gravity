"""Y1 (band), Y2 (seam algebra), Y3a-c (stepper validation, rest state, norm).  results/checks.txt, checks.json"""
import json, math, os, sys, time
import numpy as np
import y_gadget as YG, y_mesh as YM, y_prereg as P
TD = YM.TD
out, res, checks = [], {}, []
def say(s=''):
    print(s, flush=True); out.append(s)
def chk(name, ok):
    checks.append((name, bool(ok))); return 'as registered' if ok else 'NOT as registered'
t0 = time.time()
R = -P.RHO          # y_gadget's sign convention (R = rot(SZ, rho)); the mesh code uses R = exp(+i rho sz)
say('== Y1 free band, placement B, rho_x = rho_y = 0.3 (240 x 240 k points) ==')
n = 240
ks = np.linspace(-math.pi, math.pi, n, endpoint=False)
KX, KY = np.meshgrid(ks, ks, indexing='ij')
gam = (np.abs(KX) < math.pi/4) & (np.abs(KY) < math.pi/4)
rows = []
for th in (0.0, 0.003125, 0.0125, 0.05, 0.1):
    for rx, ry in ((R, 0.0), (R, R)):
        E = np.array([[YG.energy(a, b, th, rx, ry, 'B') for b in ks] for a in ks])
        e0 = YG.energy(0, 0, th, rx, ry, 'B')
        h = 1e-3
        cs = [math.sqrt(max(YG.energy(h*math.cos(f), h*math.sin(f), th, rx, ry, 'B')**2 - e0**2, 0))/h for f in np.arange(8)*math.pi/4]
        pts = {nm: YG.energy(a, b, th, rx, ry, 'B') for nm, (a, b) in dict(X=(math.pi, 0), Y=(0, math.pi), M=(math.pi, math.pi), H=(math.pi/2, math.pi/2)).items()}
        i = np.argmin(np.where(gam, 9, E))
        rows.append(dict(th=th, ry=-ry, e0=e0, gap=float(E[~gam].min()), gap_at=(float(KX.flat[i]), float(KY.flat[i])), c=cs, **pts))
        say(f"   th {th:<8} rho_y {-ry:.1f}: E(0) - 4 th {e0 - 4*th:+.1e}; smallest |E| outside the G box {E[~gam].min():.4f} at k = ({KX.flat[i]:+.3f}, {KY.flat[i]:+.3f}); "
            f"c over 8 directions {min(cs):.6f} .. {max(cs):.6f} (spread {max(cs)/min(cs) - 1:.1e}); " + '  '.join(f'E({k}) {v:.4f}' for k, v in pts.items()))
res['band'] = rows
on = [r for r in rows if r['ry'] > 0]
say('   rest energy: ' + chk('Y1 rest energy', all(abs(r['e0'] - 4*r['th']) <= 1e-12 for r in on))
    + ';  gap >= 0.5 (th <= 0.05): ' + chk('Y1 gap', all(r['gap'] >= 0.5 for r in on if r['th'] <= 0.05))
    + ';  E(Y) >= 1.0: ' + chk('Y1 E(Y)', all(r['Y'] >= 1.0 for r in on))
    + ';  isotropy 1e-6: ' + chk('Y1 isotropy', all(max(r['c'])/min(r['c']) - 1 <= 1e-6 for r in on)))

say('\n== Y2 seam matrices H ==')
res['H'] = {}
for rule in P.RULES:
    H, info = YM.seam_H(rule)
    res['H'][rule] = info
    ev = np.linalg.eigvalsh(H)
    say(f"   {rule}: nearest-neighbour solve residual {info['solve_res']:.1e} (largest angle {info['kmax']:.4f} rad); before the fix |H0 1 - 1| = {info['H0_one_dev']:.3f}; "
        f"|H - H^T| {info['sym']:.1e}  |H^2 - 1| {info['inv']:.1e}  |H 1 - 1| {info['one']:.1e};  largest |H - H0| {info['H_minus_H0']:.3f};  eigenvalues +1: {(ev > 0).sum()}, -1: {(ev < 0).sum()}")
say('   ' + chk('Y2 seam algebra', all(max(i['sym'], i['inv'], i['one']) <= 1e-12 for i in res['H'].values())))

say('\n== Y3a sparse stepper at rho = (0, 0) against the C stepper (random state, 64 rows x 64 / 65 columns, one start, 5 ticks) ==')
rng = np.random.default_rng(3)
worst = 0.0
for rule in P.RULES:
    mesh = TD.build(2.0/64, 'wall', dict(NY=64, NB=64, SEC=(0, 64)))
    ra = TD.rule_arrays(mesh, rule)
    tot = mesh['tot']
    psi = rng.normal(size=2*tot) + 1j*rng.normal(size=2*tot)
    p1, p2 = np.ascontiguousarray(psi[:tot].copy()), np.ascontiguousarray(psi[tot:].copy())
    TD.step(mesh, ra, p1, p2, 0.1, 5)
    XH, YH = YM.operators(mesh, rule, 0.1, 0.0, 0.0)
    out5 = YM.evolve(XH, YH, psi, 5)
    d = float(max(np.abs(out5[:tot] - p1).max(), np.abs(out5[tot:] - p2).max()))
    worst = max(worst, d)
    say(f'   {rule}: largest difference {d:.1e}')
res['y3a'] = worst
say('   ' + chk('Y3a = C stepper', worst <= 1e-12))

say('\n== Y3b bulk of a mesh without a start (32 rows x 16 columns) against the Bloch tick of y_gadget.py ==')
mesh = TD.build(0.0, 'wall', dict(NY=32, NB=16, SEC=(0, 16)))
tot = mesh['tot']
yy = np.repeat(np.arange(32), 16); jj = np.arange(tot) - mesh['off'][yy]
worst = 0.0
for th, rx, ry in ((0.1, P.RHO, 0.0), (0.1, P.RHO, P.RHO), (0.03, P.RHO, P.RHO)):
    XH, YH = YM.operators(mesh, 'S-cos-12', th, rx, ry)
    for m, ky in ((1, 0.3), (3, -1.1), (8, 2.9), (0, math.pi)):
        kx = 2*math.pi*m/16
        w = np.exp(1j*(kx*jj + ky*yy))
        for chi in ((1, 0), (0, 1)):
            psi = np.concatenate([chi[0]*w, chi[1]*w])
            o = YH @ (XH @ psi)
            U = YG.tick(kx, ky, th, -rx, -ry, 'B') @ np.array(chi, complex)
            inner = (yy >= 8) & (yy < 24)
            d = max(np.abs(o[:tot] - U[0]*w)[inner].max(), np.abs(o[tot:] - U[1]*w)[inner].max())
            worst = max(worst, float(d))
res['y3b'] = worst
say(f'   largest difference in the inner 16 rows: {worst:.1e}: ' + chk('Y3b = Bloch tick', worst <= 1e-12))

say('\n== Y3c rest state and norm, rho = (0.3, 0.3), 64 rows x 64 / 65 columns, one start, 50 ticks ==')
wr = wn = wu = 0.0
for rule in P.RULES:
    for th in (0.0125, 0.1, 0.2):
        mesh = TD.build(2.0/64, 'wall', dict(NY=64, NB=64, SEC=(0, 64)))
        tot = mesh['tot']
        XH, YH = YM.operators(mesh, rule, th, P.RHO, P.RHO)
        U = (YH @ XH)
        uerr = float(np.abs((U.conj().T @ U - __import__('scipy.sparse').sparse.identity(2*tot)).data).max())
        psi = np.concatenate([np.ones(tot, complex), np.zeros(tot, complex)])
        o = YM.evolve(XH, YH, psi, 50)
        d = float(max(np.abs(o[:tot] - np.exp(-4j*th*50)).max(), np.abs(o[tot:]).max()))
        r = rng.normal(size=2*tot) + 1j*rng.normal(size=2*tot)
        o = YM.evolve(XH, YH, r, 50)
        dn = float(abs((np.abs(o)**2).sum()/(np.abs(r)**2).sum() - 1))
        wr, wn, wu = max(wr, d), max(wn, dn), max(wu, uerr)
        say(f'   {rule} th {th}: rest state: largest deviation from exp(-4 i th t) {d:.1e};  random state |norm^2 ratio - 1| {dn:.1e};  largest element of U^+ U - 1 (one tick, whole mesh) {uerr:.1e}')
res['rest'], res['norm'], res['unit'] = wr, wn, wu
say('   rest <= 1e-12: ' + chk('Y3c rest state', wr <= 1e-12) + ';  norm <= 1e-12: ' + chk('Y3c norm', wn <= 1e-12))
res['checks'] = checks
res['runtime_s'] = time.time() - t0
say(f"\nruntime {res['runtime_s']:.0f} s")
open(os.path.join(P.HERE, 'results', 'checks.txt'), 'w').write('\n'.join(out) + '\n')
json.dump(res, open(os.path.join(P.HERE, 'results', 'checks.json'), 'w'), indent=1)
