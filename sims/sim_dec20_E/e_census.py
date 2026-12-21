"""E: k-space census of four-component 3D walks (no packet dynamics).  -> results/e_census.txt, .json"""
import itertools, math
import numpy as np
import e_thresholds as TH
from e_common import Report

R = Report('e_census')
say = R.say
s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0 + 0j, -1.0])]
Z2, I2, I4 = np.zeros((2, 2)), np.eye(2), np.eye(4, dtype=complex)
AL = [np.block([[Z2, m], [m, Z2]]) for m in s]
BE = np.block([[I2, Z2], [Z2, -I2]]).astype(complex)
X5 = AL[0] @ AL[1] @ AL[2] @ BE
X5 = X5/np.sqrt((X5 @ X5)[0, 0])                       # phase so that X5^2 = 1
assert np.abs(X5 - X5.conj().T).max() < 1e-12 and np.abs(X5 @ X5 - I4).max() < 1e-12
for M in AL + [BE]:
    assert np.abs(M @ X5 + X5 @ M).max() < 1e-12


def rot(ax, ang):
    ang = np.asarray(ang, float)[..., None, None]
    return np.cos(ang)*I4 - 1j*np.sin(ang)*ax


def G2(k, rho, d, Rm):
    def g(kk):
        return rot(AL[d], kk/2) @ rot(Rm, rho + 0*kk) @ rot(AL[d], -kk/2) @ rot(Rm, -rho + 0*kk)
    return g(k) @ g(-k)


def tick(k, th, kind='T0', rho=0.0):
    """k: array (..., 3).  kind: 'T0', 'T1', 'wilson', 'twisted' (the last two = T0 with gadgets)"""
    k = np.asarray(k, float)
    U = np.broadcast_to(I4, k.shape[:-1] + (4, 4))
    C = rot(BE, th + 0*k[..., 0])
    if kind.startswith('pal'):          # POST-HOC: palindromic order  Sx C Sy C Sz C  C Sz C Sy C Sx  (reads the same backwards), gadgets applied first
        for d in range(3):
            if kind != 'pal':
                U = G2(k[..., d], rho, d, BE if kind == 'pal+wilson' else X5) @ U
        Sd = [rot(AL[d], k[..., d]) for d in range(3)]
        for d in (0, 1, 2):
            U = C @ Sd[d] @ U
        for d in (2, 1, 0):
            U = Sd[d] @ C @ U
        return U
    for d in range(3):
        S = rot(AL[d], k[..., d])
        if kind == 'T1':
            U = S @ C @ U
            continue
        if kind in ('wilson', 'twisted'):
            U = G2(k[..., d], rho, d, BE if kind == 'wilson' else X5) @ U
        U = S @ C @ S @ C @ U
    return U


def phases(k, th, kind='T0', rho=0.0):
    return np.sort(np.angle(np.linalg.eigvals(tick(k, th, kind, rho))), axis=-1)


def emin(k, th, kind='T0', rho=0.0):
    return np.abs(phases(k, th, kind, rho)).min(-1)


def pos2(k, th, kind, rho):
    """the two smallest positive eigenphases (the particle's two spin states)"""
    p = phases(k, th, kind, rho)
    return p[..., 2], p[..., 3]


def ceff(th, kind, rho, n):
    """sqrt of lim (E^2 - E0^2)/k^2 along unit vector n, for both positive branches"""
    n = np.asarray(n, float)/np.linalg.norm(n)
    h = 0.05*max(th, 2e-3)
    e0 = pos2(np.zeros(3), th, kind, rho)
    out = []
    for br in (0, 1):
        d1 = (pos2(h*n, th, kind, rho)[br]**2 - e0[br]**2)/h**2
        d2 = (pos2(2*h*n, th, kind, rho)[br]**2 - e0[br]**2)/(2*h)**2
        out.append(math.sqrt(max((4*d1 - d2)/3, 0)))
    return out


rng = np.random.default_rng(5)
DIRS = [np.array(v, float) for v in itertools.product((-1, 0, 1), repeat=3) if any(v) and v > tuple(-x for x in v)] + [rng.normal(size=3) for _ in range(50)]
g = -math.pi + 2*math.pi*np.arange(TH.GRID)/TH.GRID
KG = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1)
inbox = (np.abs(KG) < math.pi/4 - 1e-9).all(-1)
wrap = lambda a: (a + math.pi) % (2*math.pi) - math.pi

say('== E0 the two-component 3D walk has no rest gap (critique, sim_dec20_critique/e1_check.py) ==')
s2 = [m for m in s]
r2 = lambda ax, a: np.cos(a)*np.eye(2) - 1j*np.sin(a)*ax
th = 0.05
ks = np.linspace(-0.6, 0.6, 61)
best = (9.0, None)
C2 = r2(s2[2], th)
for kz in np.linspace(-0.6, 0.6, 1201):
    U = r2(s2[2], kz) @ C2 @ r2(s2[2], kz) @ C2
    e = abs(math.acos(max(-1, min(1, np.trace(U).real/2))))
    best = min(best, (e, kz))
say(f"   th 0.05, k_x = k_y = 0: smallest |E| = {best[0]:.1e} at k_z = {best[1]:+.4f} (the mass rotation commutes with the z shift; zero at k_z = -th): "
    f"{R.check('E0 two components: no rest gap', best[0] <= TH.E_2COMP, 'plan')}")

say('\n== E1 four components without gadgets ==')
ok = True
for kind, fac in (('T0', 6), ('T1', 3)):
    d = max(abs(emin(np.zeros(3), t, kind) - fac*t) for t in TH.THETAS)
    ok &= d <= TH.E_REST
    say(f"   {kind}: rest energy = {fac} th to {d:.1e}")
say(f"   rest gap at k = 0 exists for a four-component local unitary rule: {R.check('E1 rest energy', ok)}")
th = 0.05
vals = (0.0, math.pi/2, -math.pi/2, math.pi)
worst, table = 0.0, {}
for kk in itertools.product(vals, repeat=3):
    n = sum(abs(abs(x) - math.pi/2) < 1e-9 for x in kk)
    p = phases(np.array(kk), th)
    exp_ = np.sort(wrap(np.array([1, 1, -1, -1])*2*(3 - n)*th + (math.pi if n % 2 else 0.0)))
    worst = max(worst, float(np.abs(wrap(p - exp_)).max()))
    table.setdefault(n, []).append(float(np.abs(p).min()))
say(f"   T0 at the 64 points k_d in {{0, +-pi/2, pi}}, th = 0.05: eigenphases = (-1)^n exp(-+ 2 i (3 - n) th) to {worst:.1e}: {R.check('E1 corner formula', worst <= TH.E_CORNER)}")
for n in sorted(table):
    say(f"      n = {n} components at +-pi/2: {len(table[n])} points, smallest |eigenphase| {min(table[n]):.4f}" + ('   <- the particle and its 7 copies (k_d = pi)' if n == 0 else '   <- LIGHTER than the particle (2 th)' if n == 2 else '   (near quasi-energy pi)'))
E = emin(KG, th)
mo = float(E[~inbox].min())
say(f"   smallest |E| outside the box |k_d| < pi/4 on a {TH.GRID}^3 grid: {mo:.6f} (2 th = {2*th}): {R.check('E1 lightest doubler at 2 th', abs(mo - 2*th) <= TH.E_MIN_T0)}")
low = int(((E < 6*th + 1e-9) & ~inbox).sum())
say(f"   grid points outside the box with |E| <= 6 th: {low}")
p = phases(KG, th)
split = float(np.abs(p[..., 3] - p[..., 2]).max())
say(f"   largest splitting of the two positive branches on the grid: {split:.3e}: {R.check('E1 no birefringence (T0)', split <= TH.E_SPIN)}")
R.data['T0'] = dict(corner_worst=worst, table={str(k): v for k, v in table.items()}, min_outside=mo, split=split)

say('\n== E2 cone speed c_eff = sqrt(E0 E\'\') in 13 lattice and 50 random directions; gamma = (c_eff/2 - 1)/th;  gaps with gadgets (rho = 0.3) ==')
res = {}
for kind in ('T0', 'wilson', 'twisted'):
    rho = 0.0 if kind == 'T0' else TH.RHO
    res[kind] = {}
    for th in TH.THETAS:
        cs = np.array([ceff(th, kind, rho, n) for n in DIRS])
        rest = float(abs(emin(np.zeros(3), th, kind, rho) - 6*th))
        E = emin(KG, th, kind, rho)
        p = phases(KG, th, kind, rho)
        io = np.unravel_index(np.argmin(np.where(inbox, 9, E)), E.shape)
        res[kind][th] = dict(cmin=float(cs.min()), cmax=float(cs.max()), cmean=float(cs.mean()), rest=rest, gap=float(E[io]), gap_at=[float(x) for x in KG[io]],
                             split=float(np.abs(p[..., 3] - p[..., 2])[inbox].max()), split_c=float(np.abs(cs[:, 0] - cs[:, 1]).max()),
                             near_pi=float((math.pi - np.abs(p)).min()))
        r = res[kind][th]
        say(f"   {kind:<8} th {th:<9g}: E(0) - 6 th {rest:.0e};  c_eff/2 - 1 from {r['cmin']/2 - 1:+.3e} to {r['cmax']/2 - 1:+.3e} (spread {r['cmax']/r['cmin'] - 1:.1e}; between the two branches {r['split_c']:.1e})"
            + (f"; gamma = {(r['cmean']/2 - 1)/th:+.4f}" if th > 0 else '') + f";  smallest |E| outside the box {r['gap']:.4f} at k/pi = ({', '.join(f'{x/math.pi:+.2f}' for x in r['gap_at'])});  branch splitting inside the box {r['split']:.1e}")
okrest = all(res[k][t]['rest'] <= TH.E_REST for k in res for t in TH.THETAS)
okiso = {k: all(res[k][t]['cmax']/res[k][t]['cmin'] - 1 <= TH.E_ISO and res[k][t]['split_c'] <= 2*TH.E_ISO for t in TH.THETAS) for k in res}
okc0 = all(abs(res[k][0.0]['cmean']/2 - 1) <= TH.E_C0 for k in res)
say(f"   rest energy 6 th with either gadget: {R.check('E2 rest energy with gadgets', okrest)};   c = 2 at th = 0: {R.check('E2 light speed', okc0)}")
for k in res:
    say(f"   {k}: cone isotropic to {TH.E_ISO}: {R.check('E2 isotropy ' + k, okiso[k])}")
for k in ('wilson', 'twisted'):
    gp = min(res[k][t]['gap'] for t in TH.THETAS)
    say(f"   {k}: smallest |E| outside the box over th <= 0.05: {gp:.4f} (>= {TH.E_GAP}): {R.check('E2 doublers gapped, ' + k, gp >= TH.E_GAP)}")
gw = (res['wilson'][0.003125]['cmean']/2 - 1)/0.003125
gt = (res['twisted'][0.003125]['cmean']/2 - 1)/0.003125
say(f"   gamma (th = 0.003125): wilson {gw:+.4f} (in {TH.E_GAMMA_WILSON}): {R.check('E2 wilson gadget keeps the th-linear speed shift', TH.E_GAMMA_WILSON[0] <= gw <= TH.E_GAMMA_WILSON[1])};   "
    f"twisted {gt:+.5f} (|.| <= {TH.E_GAMMA_TWISTED}): {R.check('E2 twisted gadget removes it', abs(gt) <= TH.E_GAMMA_TWISTED)}")
say(f"   free-fall shift = 2 gamma th: wilson {2*gw:+.3f} th (2D: +0.565 th), twisted {2*gt:+.4f} th")
R.data['cone'] = {k: {str(t): v for t, v in d.items()} for k, d in res.items()}

say('\n== E3 where the doublers go: eigenphases at the corner families with the gadgets (th = 0.05, rho = 0.3); smallest |E| and smallest distance from pi ==')
th = 0.05
for kind in ('wilson', 'twisted'):
    fam = {}
    for kk in itertools.product(vals, repeat=3):
        n = sum(abs(abs(x) - math.pi/2) < 1e-9 for x in kk)
        npi = sum(abs(x - math.pi) < 1e-9 for x in kk)
        p = phases(np.array(kk), th, kind, TH.RHO)
        f = fam.setdefault((n, npi), [9, 9])
        f[0], f[1] = min(f[0], float(np.abs(p).min())), min(f[1], float((math.pi - np.abs(p)).min()))
    say(f"   {kind}: " + ';  '.join(f"(half {n}, pi {m}): |E| >= {v[0]:.3f}, pi - |E| >= {v[1]:.3f}" for (n, m), v in sorted(fam.items()) if (n, m) != (0, 0)))
    R.data['families_' + kind] = {f'{n}_{m}': v for (n, m), v in fam.items()}
say("   (states near quasi-energy pi are not reachable from a low-energy particle on a static mesh; a mesh that changes at the tick rate could reach them)")

say('\n== E4 scan of the swap angle rho (th = 0.0125): smallest |E| outside the box, gamma ==')
scan = {}
G2s = 24
g2 = -math.pi + 2*math.pi*np.arange(G2s)/G2s
K2 = np.stack(np.meshgrid(g2, g2, g2, indexing='ij'), -1)
in2 = (np.abs(K2) < math.pi/4 - 1e-9).all(-1)
for kind in ('wilson', 'twisted'):
    row = []
    for rho in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.785):
        gp = float(emin(K2, 0.0125, kind, rho)[~in2].min())
        gm = (np.mean([ceff(0.0125, kind, rho, n) for n in DIRS[:13]])/2 - 1)/0.0125
        row.append((rho, gp, gm))
    scan[kind] = row
    say(f"   {kind}: " + ';  '.join(f"rho {r:g}: gap {a:.3f}, gamma {b:+.4f}" for r, a, b in row) + f"   ({G2s}^3 grid)")
R.data['scan'] = scan

say('\n== E5 light (th = 0): group speed / 2 - 1 = alpha k^2 at k = 0.05 along (1,0,0), (1,1,0), (1,1,1); both branches ==')
for kind in ('T0', 'wilson', 'twisted'):
    rho = 0.0 if kind == 'T0' else TH.RHO
    out = []
    for n in ((1, 0, 0), (1, 1, 0), (1, 1, 1)):
        n = np.array(n, float)/math.sqrt(sum(x*x for x in n))
        k, h = 0.05, 1e-4
        a = [(pos2((k + h)*n, 0.0, kind, rho)[b] - pos2((k - h)*n, 0.0, kind, rho)[b])/(2*h) for b in (0, 1)]
        out.append('/'.join(f'{(x/2 - 1)/k**2:+.4f}' for x in a))
    say(f"   {kind:<8}: alpha = {',  '.join(out)}")
say('\n== E6 POST-HOC (after the first run, results/e_census_firstrun.txt): the sequential tick T0 fails on its own, so the same census for a palindromic order ==')
say("   reading of the first run: T0 = (z)(y)(x) is three rotations about three axes in a fixed order; it has (i) zero-energy points at k_d = +-pi/4 (three half turns")
say("   multiply to the identity), which the mass does not lift, (ii) a cone speed that depends on direction and spin at first order in th (-1.2 th to +1.1 th),")
say("   (iii) light whose two spin states differ in speed at first order in k along (1,1,1).  The registered 'two positive branches' reading also mixed bands away from k = 0.")
k111 = np.array([1.0, 1.0, 1.0])*math.pi/4
say(f"   T0 at k = (pi/4, pi/4, pi/4): eigenphases at th = 0: {np.round(phases(k111, 0.0), 6).tolist()};  at th = 0.05: {np.round(phases(k111, 0.05), 6).tolist()}")
pal = {}
for kind in ('pal', 'pal+wilson', 'pal+twisted'):
    rho = 0.0 if kind == 'pal' else TH.RHO
    pal[kind] = {}
    for th in TH.THETAS:
        cs = np.array([ceff(th, kind, rho, n) for n in DIRS])
        E = emin(KG, th, kind, rho)
        io = np.unravel_index(np.argmin(np.where(inbox, 9, E)), E.shape)
        ii = np.unravel_index(np.argmin(np.where(inbox & (np.abs(KG).max(-1) > 0.3), E, 9)), E.shape)
        pal[kind][th] = dict(rest=float(abs(emin(np.zeros(3), th, kind, rho) - 6*th)), cmin=float(cs.min()), cmax=float(cs.max()), cmean=float(cs.mean()), gap=float(E[io]),
                             gap_at=[float(x) for x in KG[io]], inside=float(E[ii]), split_c=float(np.abs(cs[:, 0] - cs[:, 1]).max()))
        r = pal[kind][th]
        say(f"   {kind:<12} th {th:<9g}: E(0) - 6 th {r['rest']:.0e};  c_eff/2 - 1 from {r['cmin']/2 - 1:+.3e} to {r['cmax']/2 - 1:+.3e} (spread {r['cmax']/r['cmin'] - 1:.1e}, between branches {r['split_c']:.1e})"
            + (f"; gamma = {(r['cmean']/2 - 1)/th:+.4f}" if th > 0 else '') + f";  smallest |E| outside the box {r['gap']:.4f} at k/pi = ({', '.join(f'{x/math.pi:+.2f}' for x in r['gap_at'])})")
R.data['palindromic'] = {k: {str(t): v for t, v in d.items()} for k, d in pal.items()}
for kind in ('pal', 'pal+wilson', 'pal+twisted'):
    rho = 0.0 if kind == 'pal' else TH.RHO
    low = []
    E = emin(KG, 0.05, kind, rho)
    idx = np.argwhere((E < 0.3 + 1e-9) & ~inbox)
    fam = {}
    for i in idx:
        key = tuple(sorted(np.round(np.abs(KG[tuple(i)])/math.pi, 2)))
        fam[key] = min(fam.get(key, 9), float(E[tuple(i)]))
    worst = sorted(fam.items(), key=lambda kv: kv[1])[:6]
    out = []
    for n in ((1, 0, 0), (1, 1, 0), (1, 1, 1)):
        n = np.array(n, float)/math.sqrt(sum(x*x for x in n))
        k, h = 0.05, 1e-4
        a = [(pos2((k + h)*n, 0.0, kind, rho)[b] - pos2((k - h)*n, 0.0, kind, rho)[b])/(2*h) for b in (0, 1)]
        out.append('/'.join(f'{(x/2 - 1)/k**2:+.4f}' for x in a))
    say(f"   {kind:<12}: th 0.05: {len(idx)} grid points outside the box with |E| <= 6 th; lowest families (|k|/pi sorted: |E|): " + ', '.join(f'{k}: {v:.4f}' for k, v in worst) + f";  light alpha along (100), (110), (111): {', '.join(out)}")
say("   verdict in the summary line of README.md; these rows are post-hoc and carry no registered comparison.")

say("\n   Cost of the twisted gadget, stated: X is odd under parity (it is beta gamma_5 up to a phase), so the k^2 term is a parity-odd 'twisted mass';")
say("   whether it survives seams, composites and interactions is untested.  In the two-component 2D walk no fifth matrix exists, so the 2D shift cannot be removed this way.")
R.close()
