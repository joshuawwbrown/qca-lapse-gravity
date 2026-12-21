"""F3, 2D: one column start moved by one row on the gapped mesh of item D (vendor/d_ops.py, both gadgets); what the new slot holds.
Part 1 (registered, prereg_f3.py P1, M9): the registered ramp O_A (O_A^+ O_B)^s with the slot empty / copied / split.
Part 2 (added, results/run_notes.txt): the fractional cell on this mesh.     -> results/f3_mesh2d.txt, .json"""
import math, os, sys, time
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import prereg_f3 as PR
from common import Report, HERE, logslope

sys.path.insert(0, os.path.join(HERE, 'vendor'))
import d_ops as DO                                            # unchanged copy of sim_dec20_C/d_ops.py

R = Report('f3_mesh2d')
say = R.say
NY = NB = 64
RULE, TH, RHO = 'S-cos-12', PR.TH, PR.RHO
WIN = DO.windows(512, PR.E_CUT)
ys, ins = NY//2, NB//2
mA, mB = DO.build(NY, NB, ys, ins, spare=True), DO.build(NY, NB, ys - 1, ins)
fA, fB = DO.factors(mA, RULE, TH, RHO, RHO), DO.factors(mB, RULE, TH, RHO, RHO)
ramp = DO.Ramp(fA, fB)
UA, UB = DO.product(fA), DO.product(fB)
tot = mB['tot']
cells = tot - 1
SP = mA['spare']
LN, RN = int(mB['left'][SP]), int(mB['right'][SP])
row = np.concatenate([np.full(mB['n'][y], y) for y in range(NY)])
sched = lambda T: [math.sin(math.pi*t/(2*T))**2 for t in range(1, T + 1)]


def state(q, content):
    psi = np.zeros(2*tot, complex)
    psi[:tot] = np.exp(1j*q*row)
    c = PR.ISO26
    for o in (0, tot):
        l, r = psi[o + LN], psi[o + RN]
        if content == 'empty':
            psi[o + SP] = 0
        elif content == 'Y':
            psi[o + LN], psi[o + SP] = l/math.sqrt(2), l/math.sqrt(2)
        elif content == 'iso26':
            psi[o + LN], psi[o + SP], psi[o + RN] = c['a']*l - c['e']*r, c['b']*(l + r), c['a']*r - c['e']*l
    return psi/np.linalg.norm(psi)


def measure(a, b, Eb):
    ov = np.vdot(b, a)
    d = a - ov*b
    dn = float(np.vdot(d, d).real)
    w = DO.read(UB, a, WIN, 512)
    hd = DO.read(UB, d/math.sqrt(dn), WIN, 512)['high']*dn if dn > 1e-24 else 0.0
    return dict(exc=(1 - abs(ov)**2)*cells, high_d=hd*cells, h=(w['energy'] - Eb['energy'])*cells, high=(w['high'] - Eb['high'])*cells, neg=(w['neg'] - Eb['neg'])*cells)


say(f"== F3-2D-0 mesh {NY} rows x {NB} / {NB + 1} columns, {RULE}, th {TH}, both gadgets (rho {RHO}); new slot {SP}, row neighbours {LN}, {RN} ==")
rB = np.zeros(2*tot, complex)
rB[:tot] = 1
rB /= np.linalg.norm(rB)
st = float(np.abs(UB @ rB - np.exp(-4j*TH)*rB).max())
say(f"   rest state of the final mesh stationary to {st:.1e};  local blocks of the registered ramp unitary to {ramp.unit:.1e}: {R.check('F3-2D-0 code checks', st < 1e-12 and ramp.unit < 1e-11, 'mine')}")
say("   Readings per density (x cells), all against the reference b = the copied (slot full) state evolved on the final mesh:  exc = 1 - |<b|a>|^2;")
say("   high_d = part of the difference vector at |E| > 0.55;  h = <|E|>_a - <|E|>_b;  high = high-energy share of a minus that of b.")

QS = (0.0, 2*math.pi/NY, 8*math.pi/NY)
TS = (1, 16, 64, 256)
res = {}
say("\n== F3-2D-1 registered ramp; rows = what the slot holds; per T: exc / high_d / h ==")
for q in QS:
    b0 = state(q, 'copy')
    Eb = DO.read(UB, b0, WIN, 512)
    say(f"   -- row phase q = {q:.4f} (reference: <|E|> = {Eb['energy']:.5f}, high share {Eb['high']:.2e}) --")
    for content in ('empty', 'copy', 'Y', 'iso26'):
        line = []
        for T in (TS if q != QS[2] else TS[:1]):                # q = 0.393 is only needed for the sudden births (M9)
            a, b = state(q, content), b0.copy()
            for s in sched(T):
                a = ramp.tick(a, s)
                b = UB @ b
            m = measure(a, b, Eb)
            res[f'{q:.4f}|{content}|{T}'] = m
            line.append(f"T {T}: {m['exc']:.3e} / {m['high_d']:.3e} / {m['h']:+.3e}")
        say(f"   {content:6s} " + ';   '.join(line))
R.data['registered_ramp'] = res
g = lambda q, c, T, k='exc': res[f'{q:.4f}|{c}|{T}'][k]
v = [g(QS[1], 'copy', T) for T in (16, 64, 256)]
say(f"   P1 born full, q = 0.098: exc x cells at T = 16, 64, 256 = {v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f} (critique 1.3, 8.5, 21.6 within 15 %): "
    f"{R.check('P1 born full: slower is worse for moving matter (2D)', all(abs(x/PR.P1_VALUES[T] - 1) <= PR.P1_TOL for x, T in zip(v, (16, 64, 256))))}")
say(f"      of which above the low band (high_d): {', '.join(f'{g(QS[1], "copy", T, "high_d"):.2f}' for T in (16, 64, 256))};  heat h: {', '.join(f'{g(QS[1], "copy", T, "h"):+.3f}' for T in (16, 64, 256))}")
e0, e4 = g(0.0, 'empty', 1), g(QS[2], 'empty', 1)
c0 = max(g(q, 'copy', 1) for q in QS)
y0, y4, i0, i4 = g(0.0, 'Y', 1), g(QS[2], 'Y', 1), g(0.0, 'iso26', 1), g(QS[2], 'iso26', 1)
M9 = PR.M9
ok9 = (M9['empty'][0] <= e0 <= M9['empty'][1] and c0 <= M9['copy'] and M9['Y'][0] <= y0 <= M9['Y'][1] and M9['iso26'][0] <= i0 <= M9['iso26'][1]
       and all(abs(a/b_ - 1) <= M9['same'] for a, b_ in ((e4, e0), (y4, y0), (i4, i0))))
say(f"   M9 sudden, exc x cells at q = 0 / 0.393: empty {e0:.4f} / {e4:.4f} (0.9 .. 1.1);  copy {c0:.1e} (0 by construction);  Y {y0:.4f} / {y4:.4f} (0.1 .. 0.25);  "
    f"iso26 {i0:.4f} / {i4:.4f} (0.05 .. 0.15): {R.check('M9 2D sudden births: empty 1 cell, Y 0.17, rule 26 0.10, copy 0', ok9, 'mine')}")
say(f"      their heat h at q = 0: empty {g(0.0, 'empty', 1, 'h'):.3f}, Y {g(0.0, 'Y', 1, 'h'):.3f}, iso26 {g(0.0, 'iso26', 1, 'h'):.3f}, copy {g(0.0, 'copy', 1, 'h'):.1e}   (1D ring: 1.39, 0.22, 0.10, 0)")

# ------------------------------------------------------------------------------------------------ part 2: fractional cell in 2D
say("\n== F3-2D-2 ADDED (run_notes.txt): fractional cell on the 2D mesh.  factor(g) = O_A T_g W0 (W0^+ W)^g T_g^+ for every mesh-dependent factor ==")
say("   CORRECTED after its first run (results/f3_mesh2d_firstrun.txt): there the start F0 was 'flip along the rest spinor' or 'identity' only, and for the two Sx")
say("   factors W0^+ W kept an eigenvalue -1, whose fractional power is a complex link phase (the fault diagnosed in item D).  Now F0 may also flip the whole slot;")
say("   the start with no eigenvalue -1 and the smallest rotation angles is taken.")


class Frac:
    def __init__(self, choose='levels'):
        """choose = 'angles': per factor, the admissible start with the smallest rotation angles (second run);
        'levels': among all admissible combinations, the one that puts the unlinked slot's two quasi-energies farthest from the low band."""
        import itertools
        v = np.zeros(2*tot, complex)
        v[:tot] = 1.0
        sl2 = [SP, tot + SP]
        fac = []
        for (name, MA, dep), (_n, MB, _d) in zip(fA, fB):
            MAc = MA.tocsr()
            m2 = MAc[sl2][:, sl2].toarray()
            if dep:
                W = (MA.conj().T @ MB).tocsr()
                D = (W - sp.identity(2*tot, format='csr')).tocoo()
                big = np.abs(D.data) > 1e-13
                S = np.unique(np.concatenate([D.row[big], D.col[big], sl2]))
                Wd = W[S][:, S].toarray()
                v1 = v[S]
                isp = np.isin(S, sl2)
                e = np.where(isp, v1, 0)
                u = v1 - e
                fix = float(np.abs(Wd @ v1 - v1).max())
                nu, ne = np.linalg.norm(u), np.linalg.norm(e)
                uh, eh = u/nu, e/ne
                es = np.array([eh[np.where(S == i)[0][0]] for i in sl2])
                cands = []
                for flip in ('slot', 'spinor', 'none'):       # start: flip the whole new slot / flip it along the stage's rest spinor / leave it
                    P0 = np.diag(isp.astype(complex)) if flip == 'slot' else (np.outer(eh, eh.conj()) if flip == 'spinor' else 0)
                    F0 = np.eye(len(S), dtype=complex) - 2*P0
                    T0 = self.rot(uh, eh, -math.atan2(ne, nu))
                    W0 = T0.conj().T @ F0 @ T0
                    Tm, Z = sl.schur(W0.conj().T @ Wd, output='complex')
                    al = np.angle(np.diag(Tm))
                    off = float(np.abs(Tm - np.diag(np.diag(Tm))).max())
                    near = float(np.abs(np.abs(al) - math.pi).min())
                    f2 = -np.eye(2) if flip == 'slot' else (np.eye(2) - 2*np.outer(es, es.conj()) if flip == 'spinor' else np.eye(2))
                    if near > 0.05:                           # no eigenvalue -1 in W0^+ W: its power is then a real rotation (no link phase)
                        cands.append(dict(flip=flip, W0=W0, Z=Z, al=al, off=off, near=near, slot2=m2 @ f2, amax=float(np.abs(al).max())))
                fac.append(dict(name=name, MA=MAc, dep=True, S=S, uh=uh, eh=eh, phi1=math.atan2(ne, nu), ratio=ne/nu, fix=fix, cands=cands))
            else:
                fac.append(dict(name=name, MA=MAc, dep=False, slot2=m2))
            v = MB @ v
        deps = [f for f in fac if f['dep']]
        self.admissible = {f"{i}:{f['name']}": [c['flip'] for c in f['cands']] for i, f in enumerate(deps)}

        def levels(combo):
            M2 = np.eye(2, dtype=complex)
            it = iter(combo)
            for f in fac:
                M2 = (next(it)['slot2'] if f['dep'] else f['slot2']) @ M2
            return sorted((-np.angle(np.linalg.eigvals(M2))).tolist())
        combos = list(itertools.product(*[f['cands'] for f in deps]))
        if choose == 'angles':
            pick = tuple(min(f['cands'], key=lambda c: c['amax']) for f in deps)
        else:
            pick = max(combos, key=lambda cb: (round(min(abs(x) for x in levels(cb)), 6), -sum(c['amax'] for c in cb)))
        self.levels0 = levels(pick)
        self.n_combos = len(combos)
        self.all_levels = sorted({tuple(round(x, 3) for x in levels(cb)) for cb in combos})
        self.steps, self.info = [], []
        it = iter(pick)
        for f in fac:
            if f['dep']:
                c = next(it)
                self.steps.append((f['MA'], (f['S'], f['uh'], f['eh'], f['phi1'], f['ratio'], c['W0'], c['Z'], c['al'])))
                self.info.append(dict(name=f['name'], block=len(f['S']), fixes_rest=f['fix'], flip=c['flip'], gap_to_minus_one=c['near'], normal=c['off'], max_angle=c['amax']))
            else:
                self.steps.append((f['MA'], None))

    @staticmethod
    def rot(uh, eh, delta):
        """rotation by delta in the plane (uh, eh), from uh towards eh"""
        n = len(uh)
        return (np.eye(n, dtype=complex) + (math.cos(delta) - 1)*(np.outer(uh, uh.conj()) + np.outer(eh, eh.conj()))
                + math.sin(delta)*(np.outer(eh, uh.conj()) - np.outer(uh, eh.conj())))

    def Q(self, c, g):
        S, uh, eh, phi1, ratio, W0, Z, al = c
        Tg = self.rot(uh, eh, math.atan2(g*ratio, 1.0) - phi1)
        return Tg @ W0 @ (Z*np.exp(1j*g*al)) @ Z.conj().T @ Tg.conj().T

    def tick(self, psi, g):
        for M, c in self.steps:
            if c is not None:
                S = c[0]
                psi = psi.copy()
                psi[S] = self.Q(c, g) @ psi[S]
            psi = M @ psi
        return psi


say("   CORRECTED again after the third run (results/f3_mesh2d_thirdrun.txt): one level of the unlinked slot sat at the rest energy 0.2 (in the 1D kernel both sit")
say("   at +-1.4) and moving matter was hot.  Variant 'levels' chooses the starts jointly so that both slot levels leave the low band; variant 'angles' is the second")
say("   run's choice (smallest rotation angles).  After the fourth run (f3_mesh2d_fourthrun.txt: 'levels' is colder at rest and HOTTER for moving matter) both are run.")
rng = np.random.default_rng(7)
rA = np.zeros(2*tot, complex)
rA[:tot] = 1
rA[SP] = 0
rAn = rA/np.linalg.norm(rA)
EA = DO.read(UA, rAn, WIN, 512)
TS2 = (1, 16, 64, 256, 1024)
QD = (QS[1]/4, QS[1]/2, QS[1])
REF = {q: (state(q, 'copy'), DO.read(UB, state(q, 'copy'), WIN, 512)) for q in (0.0,) + QD}


def spectrum(step, vec0, n=256):
    """local spectral density of a state under a fixed tick: weight at 0.15 < E < 0.6 (the low band) and the energy of the largest peak"""
    C = np.zeros(n + 1, complex)
    psi = vec0()
    ref = psi.copy() if not isinstance(psi, tuple) else tuple(x.copy() for x in psi)
    dot = (lambda u, w: np.vdot(u, w)) if not isinstance(psi, tuple) else (lambda u, w: np.vdot(u[0], w[0]) + np.vdot(u[1], w[1]))
    C[0] = 1.0
    for t in range(1, n + 1):
        psi = step(psi)
        C[t] = dot(ref, psi)
    E = np.linspace(-math.pi, math.pi, 1025)
    w = 0.5*(1 + np.cos(math.pi*np.arange(n + 1)/n))
    rho = (w[0]*C[0]).real + 2*((w[1:]*C[1:])[None, :]*np.exp(1j*np.outer(E, np.arange(1, n + 1)))).real.sum(1)
    rho = np.clip(rho, 0, None)
    rho /= rho.sum()
    return float(rho[(E > 0.15) & (E < 0.6)].sum()), float(E[np.argmax(rho)])


def frac_part(choose):
    F = Frac(choose)
    out = dict(info=F.info, levels0=F.levels0)
    say(f"\n   ---- variant '{choose}': unlinked slot's levels {F.levels0[0]:+.3f}, {F.levels0[1]:+.3f};  starts: " + ', '.join(f"{i['name']} {i['flip']}" for i in F.info) + " ----")
    say(f"   admissible starts (no eigenvalue -1): {F.admissible};  slot levels reachable: {F.all_levels}")
    say(f"   largest block {max(i['block'] for i in F.info)} slots;  W keeps the stage's rest vector to {max(i['fixes_rest'] for i in F.info):.1e};  largest rotation angle {max(i['max_angle'] for i in F.info):.3f};  "
        f"closest eigen-angle to pi: {min(i['gap_to_minus_one'] for i in F.info):.3f} away")
    x = rng.normal(size=2*tot) + 1j*rng.normal(size=2*tot)
    x /= np.linalg.norm(x)
    e1 = float(np.abs(F.tick(x, 1.0) - UB @ x).max())
    un = max(abs(np.linalg.norm(F.tick(x, g_)) - 1) for g_ in (0.0, 0.3, 0.7))
    restg = 0.0
    for g_ in (0.0, 0.3, 0.7, 1.0):
        vg = np.zeros(2*tot, complex)
        vg[:tot] = 1.0
        vg[SP] = g_
        restg = max(restg, float(np.abs(F.tick(vg, g_) - np.exp(-4j*TH)*vg).max()))
    e0_ = float(np.abs(F.tick(rA, 0.0) - UA @ rA).max())
    built = restg < 1e-9 and e1 < 1e-9 and un < 1e-9 and e0_ < 1e-9
    say(f"   (a) tick(g = 1) - U_B {e1:.1e};  tick(g = 0) on the old mesh's rest state - U_A {e0_:.1e};  norm kept to {un:.1e};  uniform state with g in the slot at rest for g = 0, 0.3, 0.7, 1 to {restg:.1e}: "
        f"{R.check(f'2D fractional cell ({choose}): the construction closes', built, 'mine')}")
    out['built'] = built
    if not built:
        say("   The construction does not close on this mesh; this variant is NOT built.")
        return out
    fr = {}
    say("   one move, slot empty at the start; per T: exc / high / h   (high = share of the final state above |E| = 0.55 minus the reference's)")
    for q in (0.0,) + QD:
        b0, Eb = REF[q]
        line = []
        for T in (TS2 if q in (0.0, QS[1]) else (256, 1024)):
            a, b = state(q, 'empty'), b0.copy()
            for s in sched(T):
                a = F.tick(a, s)
                b = UB @ b
            m = measure(a, b, Eb)
            fr[f'{q:.4f}|{T}'] = m
            line.append(f"T {T}: {m['exc']:.3e} / {m['high']:.3e} / {m['h']:+.3e}")
        say(f"   q = {q:.4f} (wave energy {Eb['energy']:.4f}): " + ';   '.join(line))
    say("   closed cycle at rest (in over T, out over T): left in the slot / high / h, measured on the old mesh")
    cyc, line = {}, []
    for T in TS2:
        a = rAn.copy()
        s_ = sched(T)
        for s in s_ + s_[-2::-1] + [0.0]:
            a = F.tick(a, s)
        left = float(abs(a[SP])**2 + abs(a[tot + SP])**2)*cells
        w = DO.read(UA, a, WIN, 512)
        cyc[T] = dict(left=left, high=(w['high'] - EA['high'])*cells, h=(w['energy'] - EA['energy'])*cells)
        line.append(f"T {T}: {left:.2e} / {cyc[T]['high']:.3e} / {cyc[T]['h']:+.3e}")
    say("   " + ';   '.join(line))
    out['one_move'], out['cycle'] = fr, cyc
    h0 = {T: fr[f'{0.0:.4f}|{T}'] for T in TS2}
    slope = logslope([64, 256, 1024], [abs(h0[T]['h']) for T in (64, 256, 1024)])
    say(f"   (b) at rest: high at T = 256: {h0[256]['high']:.2e} (<= 1e-3; registered rule {g(0.0, 'empty', 256, 'high_d'):.2f});  h = {', '.join(f'{h0[T]["h"]:.3e}' for T in TS2)};  log-slope 64 .. 1024: {slope:.2f} (<= -1): "
        f"{R.check(f'2D fractional cell ({choose}): cold at rest, falling with T', abs(h0[256]['high']) <= 1e-3 and slope <= -1.0, 'mine')}")
    lf = max(cyc[T]['left'] for T in (64, 256, 1024))
    say(f"   (c) closed cycle: left in the slot at T >= 64 at most {lf:.1e} (<= 1e-3): {R.check(f'2D fractional cell ({choose}): the slot leaves empty', lf <= 1e-3, 'mine')}")
    hq = {T: fr[f'{QS[1]:.4f}|{T}']['h'] for T in TS2}
    say(f"   (d) moving matter, q = 0.098: h at T = 16, 64, 256, 1024: {hq[16]:+.3e}, {hq[64]:+.3e}, {hq[256]:+.3e}, {hq[1024]:+.3e};  |h(256)| <= |h(16)|: "
        f"{R.check(f'2D fractional cell ({choose}): not worse when slower', abs(hq[256]) <= abs(hq[16]), 'mine')}")
    for T in (256, 1024):
        part = [fr[f'{q:.4f}|{T}']['h'] - h0[T]['h'] for q in QD]
        say(f"       T = {T}: h(q) - h(0) = {', '.join(f'{x:+.3e}' for x in part)} for q = {', '.join(f'{q:.4f}' for q in QD)};  log-slope in q: {logslope(QD, part):.2f}")
        out[f'q_slope_{T}'] = logslope(QD, part)
    cs = logslope([64, 256, 1024], [abs(cyc[T]['h']) for T in (64, 256, 1024)])
    A = abs(cyc[1024]['h'])*1024**(-cs)
    out['law'] = dict(slope=cs, A=A, T_need=(A/PR.EARTH_H_MAX)**(-1/cs) if cs < 0 else float('inf'))
    say(f"   closed-cycle heat at rest = {A:.2g} T^{cs:.2f}  ->  below {PR.EARTH_H_MAX:g} for T >= {out['law']['T_need']:.1e} ticks (available {PR.EARTH_TICKS:g}).")

    def slot_vec():
        e = np.zeros(2*tot, complex)
        e[SP] = 1.0
        return e
    sp_ = [spectrum(lambda p, g_=g_: F.tick(p, g_), slot_vec) for g_ in (0.1, 0.3, 0.5, 0.7, 0.9)]
    out['slot_spectrum'] = sp_
    say("   where the slot's own state sits while it is being linked (local spectrum of the slot, 256 ticks at fixed g = 0.1, 0.3, 0.5, 0.7, 0.9):")
    say("      share inside the low band 0.15 < E < 0.6: " + ', '.join(f'{x[0]:.3f}' for x in sp_) + ";   largest peak at E = " + ', '.join(f'{x[1]:+.2f}' for x in sp_))
    return out


VAR = {c: frac_part(c) for c in ('angles', 'levels')}
R.data['frac'] = VAR
import f3_ring as FR


def ring_step(kind, g_):
    def f(p):
        a_, b_ = p[0].copy(), p[1].copy()
        FR.evolve(a_, b_, kind, [FR.Q_frac(g_)])
        return (a_, b_)
    return f


def ring_slot():
    a_, b_ = np.zeros(FR.N1, complex), np.zeros(FR.N1, complex)
    a_[FR.J0] = b_[FR.J0] = 1/math.sqrt(2)
    return (a_, b_)


say("\n== F3-2D-3 the same reading on the 1D ring, where the fractional cell is cold for moving matter ==")
ring = {}
for kind in ('wilson', 'twisted'):
    M2 = np.zeros((2, 2), complex)
    for j in range(2):
        a_, b_ = np.zeros(FR.N1, complex), np.zeros(FR.N1, complex)
        (a_ if j == 0 else b_)[FR.J0] = 1.0
        FR.evolve(a_, b_, kind, [FR.Q_frac(0.0)])
        M2[:, j] = [a_[FR.J0], b_[FR.J0]]
    lv = sorted((-np.angle(np.linalg.eigvals(M2))).tolist())
    sp_ = [spectrum(ring_step(kind, g_), ring_slot) for g_ in (0.1, 0.3, 0.5, 0.7, 0.9)]
    ring[kind] = dict(levels0=lv, slot_spectrum=sp_)
    say(f"   {kind:8s}: unlinked slot's levels {lv[0]:+.3f}, {lv[1]:+.3f};  share inside the low band at g = 0.1 .. 0.9: " + ', '.join(f'{x[0]:.3f}' for x in sp_) + ";   largest peak at E = " + ', '.join(f'{x[1]:+.2f}' for x in sp_))
R.data['ring_slot'] = ring
say("   reading: README, section F3 ('what is left').")
R.close()
