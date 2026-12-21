"""F3, 1D: a cell is inserted into a ring under a plane wave of momentum q; what the new slot holds and how its links are made.
usage: f3_ring.py run wilson | twisted | none   -> results/f3_rows_<kind>.json
       f3_ring.py report                        -> results/f3_ring.txt, .json
Kernel: f3_ring.c (libf3ring.so).  Pre-registration: prereg_f3.py."""
import ctypes, json, math, os, sys, time
import numpy as np
import bandlib as B
import prereg_f3 as PR
from common import Report, RES, HERE, logslope

N, TH, RHO, ECUT = PR.N_RING, PR.TH, PR.RHO, PR.E_CUT
N1, J0 = N + 1, N//2
_lib = ctypes.CDLL(os.path.join(HERE, 'libf3ring.so'))
_P = np.ctypeslib.ndpointer
_lib.f3_run.argtypes = [_P(np.complex128), _P(np.complex128), ctypes.c_long, ctypes.c_long, ctypes.c_long, _P(np.complex128), ctypes.c_int, ctypes.c_double, ctypes.c_double]
_lib.f3_run.restype = None
AXIS = dict(none=0, wilson=1, twisted=2)
SWAP = np.array([0, 1, 1, 0], complex)
FLIP = np.array([1, 0, 0, -1], complex)
ONE = np.array([1, 0, 0, 1], complex)


def tick_of(kind):
    return B.Tick('c1', 'wilson' if kind == 'none' else kind, 0.0 if kind == 'none' else RHO)


def Q_reg(s):
    e = np.exp(1j*math.pi*s)
    return np.array([(1 + e)/2, (1 - e)/2, (1 - e)/2, (1 + e)/2])


def Q_frac(g):
    return np.array([1 - g*g, 2*g, 2*g, g*g - 1], complex)/(1 + g*g)


def schedule(T):
    return [math.sin(math.pi*t/(2*T))**2 for t in range(1, T + 1)]


def evolve(a, b, kind, Qs, th=TH):
    Qs = np.ascontiguousarray(np.array(Qs, complex).reshape(-1))
    _lib.f3_run(a, b, len(a), J0, len(Qs)//4, Qs, AXIS[kind], RHO, th)


class Band:
    """band data of the uniform ring of n slots"""
    def __init__(self, kind, n, th=TH):
        self.n = n
        self.k = 2*math.pi*np.fft.fftfreq(n)
        self.E, self.NS, _ = B.decomp(tick_of(kind).U(self.k, th, pos=0))

    def read(self, a, b, q):
        fa, fb = np.fft.fft(a)/math.sqrt(self.n), np.fft.fft(b)/math.sqrt(self.n)
        tot = np.abs(fa)**2 + np.abs(fb)**2
        ns = (fa.conj()*(self.NS[:, 0, 0]*fa + self.NS[:, 0, 1]*fb) + fb.conj()*(self.NS[:, 1, 0]*fa + self.NS[:, 1, 1]*fb)).real
        pp, pm = 0.5*(tot + ns), 0.5*(tot - ns)
        nrm = float(tot.sum())
        low = self.E <= ECUT
        return dict(norm=nrm, E=float((tot*self.E).sum()/nrm), high=float(tot[~low].sum()/nrm), neg=float(pm[low].sum()/nrm),
                    back=float(pp[low & (self.k*q < 0)].sum()/nrm) if q != 0 else 0.0, dbl=float(tot[np.abs(self.k) > math.pi/4].sum()/nrm))


def plane_wave(kind, n_mode, th=TH):
    """positive-band plane wave of q = 2 pi n / N on the N live cells, in the slot order of the ring with the new slot at J0 (empty)"""
    q = 2*math.pi*n_mode/N
    _E, NS, _ = B.decomp(tick_of(kind).U(np.array([q]), th, pos=0))
    u = 0.5*(np.eye(2) + NS[0]) @ np.array([1.0, 0.3 + 0.2j])
    u /= np.linalg.norm(u)
    x = np.arange(N)
    w = np.exp(1j*q*x)/math.sqrt(N)
    a, b = np.zeros(N1, complex), np.zeros(N1, complex)
    slot = x + (x >= J0)
    a[slot], b[slot] = u[0]*w, u[1]*w
    return a, b, q


def birth(a, b, content):
    L, R = J0 - 1, J0 + 1
    for x in (a, b):
        l, r = x[L], x[R]
        if content == 'copy':
            x[J0] = l
        elif content == 'mean':
            x[J0] = 0.5*(l + r)
        elif content == 'Y':
            x[L], x[J0] = l/math.sqrt(2), l/math.sqrt(2)
        elif content == 'iso26':
            c = PR.ISO26
            x[L], x[J0], x[R] = c['a']*l - c['e']*r, c['b']*(l + r), c['a']*r - c['e']*l
        elif content != 'empty':
            raise ValueError(content)
    nrm = math.sqrt(float((np.abs(a)**2 + np.abs(b)**2).sum()))
    a /= nrm
    b /= nrm
    return nrm*nrm


COMBOS = ([('empty', 'sudden', 1)] + [('empty', 'reg', T) for T in PR.T_LIST] + [('empty', 'frac', T) for T in PR.T_LIST]
          + [('copy', 'sudden', 1)] + [('copy', 'reg', T) for T in PR.T_LIST] + [('mean', 'sudden', 1), ('Y', 'sudden', 1), ('iso26', 'sudden', 1)])


def Qlist(link, T):
    if link == 'sudden':
        return [SWAP]
    return [Q_reg(s) if link == 'reg' else Q_frac(s) for s in schedule(T)]


def run_kind(kind):
    t0 = time.time()
    bandB, bandA = Band(kind, N1), Band(kind, N)
    out = dict(kind=kind, rows=[], cycle=[], checks={})
    # ---- code checks
    m = 37
    k = 2*math.pi*m/N1
    E, NS, _ = B.decomp(tick_of(kind).U(np.array([k]), TH, pos=0))
    u = 0.5*(np.eye(2) + NS[0]) @ np.array([1.0, 0.5])
    u /= np.linalg.norm(u)
    w = np.exp(1j*k*np.arange(N1))/math.sqrt(N1)
    a, b = u[0]*w, u[1]*w
    a0, b0 = a.copy(), b.copy()
    evolve(a, b, kind, [SWAP]*3)
    out['checks']['eigen'] = float(max(np.abs(a - np.exp(-3j*E[0])*a0).max(), np.abs(b - np.exp(-3j*E[0])*b0).max())*math.sqrt(N1))
    rest = 0.0
    E0, NS0, _ = B.decomp(tick_of(kind).U(np.array([0.0]), TH, pos=0))
    u0 = 0.5*(np.eye(2) + NS0[0]) @ np.array([1.0, 0.5])
    u0 /= np.linalg.norm(u0)
    for g in (0.0, 0.3, 0.7, 1.0):
        prof = np.ones(N1)
        prof[J0] = g
        a, b = u0[0]*prof.astype(complex), u0[1]*prof.astype(complex)
        a1, b1 = a.copy(), b.copy()
        evolve(a1, b1, kind, [Q_frac(g)])
        rest = max(rest, float(np.abs(a1 - np.exp(-1j*E0[0])*a).max() + np.abs(b1 - np.exp(-1j*E0[0])*b).max()))
    out['checks']['frac_rest'] = rest
    full = 0.0
    for s in (0.3, 0.7):
        a, b = u0[0]*np.ones(N1, complex), u0[1]*np.ones(N1, complex)
        a1, b1 = a.copy(), b.copy()
        evolve(a1, b1, kind, [Q_reg(s)])
        full = max(full, float(np.abs(a1 - np.exp(-1j*E0[0])*a).max() + np.abs(b1 - np.exp(-1j*E0[0])*b).max()))
    out['checks']['reg_full_rest'] = full
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=N1) + 1j*rng.normal(size=N1), rng.normal(size=N1) + 1j*rng.normal(size=N1)
    n0 = float((np.abs(a)**2 + np.abs(b)**2).sum())
    evolve(a, b, kind, [Q_frac(0.4), Q_reg(0.6), SWAP, FLIP])
    out['checks']['unitary'] = abs(float((np.abs(a)**2 + np.abs(b)**2).sum())/n0 - 1)
    # ---- runs
    for n_mode in PR.Q_MODES:
        a0, b0, q = plane_wave(kind, n_mode)
        Eq = float(B.E1(tick_of(kind), q, TH)[0])
        Eq1 = float(B.E1(tick_of(kind), 2*math.pi*n_mode/N1, TH)[0])           # the wave of the same winding on the final ring
        for content, link, T in COMBOS:
            a, b = a0.copy(), b0.copy()
            nb = birth(a, b, content)
            evolve(a, b, kind, Qlist(link, T))
            r = bandB.read(a, b, q)
            out['rows'].append(dict(q=q, n=n_mode, content=content, link=link, T=T, norm_birth=nb, h=(r['E'] - Eq)*N, x=(r['E'] - Eq1)*N, high=r['high']*N, neg=r['neg']*N,
                                    back=r['back']*N, dbl=r['dbl']*N, nerr=abs(r['norm'] - 1), work=(Eq1 - Eq)*N))
        for link in ('frac', 'reg'):                                           # closed cycle with the empty slot: in over T, out over T, slot removed
            for T in PR.T_LIST:
                a, b = a0.copy(), b0.copy()
                s = schedule(T)
                s = s + s[-2::-1] + [0.0]
                evolve(a, b, kind, [Q_reg(x) if link == 'reg' else Q_frac(x) for x in s])
                left = float(abs(a[J0])**2 + abs(b[J0])**2)
                r = bandA.read(np.delete(a, J0), np.delete(b, J0), q)
                out['cycle'].append(dict(q=q, n=n_mode, link=link, T=T, left=left*N, h=(r['E'] - Eq)*N, high=r['high']*N, neg=r['neg']*N, back=r['back']*N, lost=(1 - r['norm'])*N))
        print(f"   {kind} mode {n_mode} (q = {q:.4g}) done, {time.time() - t0:.0f} s", flush=True)
    # ---- ADDED after the first run: the candidate rule (empty slot, fractional cell, closed cycle, matter at rest) at other coin angles
    out['theta_scan'] = []
    for th in (0.2, 0.05, 0.0125, 0.003125):
        bA = Band(kind, N, th)
        a0, b0, _q = plane_wave(kind, 0, th)
        E0 = float(B.E1(tick_of(kind), 0.0, th)[0])
        for T in PR.T_LIST:
            a, b = a0.copy(), b0.copy()
            s = schedule(T)
            s = s + s[-2::-1] + [0.0]
            evolve(a, b, kind, [Q_frac(x) for x in s], th)
            left = float(abs(a[J0])**2 + abs(b[J0])**2)
            r = bA.read(np.delete(a, J0), np.delete(b, J0), 0.0)
            out['theta_scan'].append(dict(th=th, T=T, h=(r['E'] - E0)*N, left=left*N, high=r['high']*N))
    print(f"   {kind} coin-angle scan done, {time.time() - t0:.0f} s", flush=True)
    out['runtime_s'] = time.time() - t0
    json.dump(out, open(os.path.join(RES, f'f3_rows_{kind}.json'), 'w'), indent=1, default=float)


def report():
    R = Report('f3_ring')
    say = R.say
    D = {k: json.load(open(os.path.join(RES, f'f3_rows_{k}.json'))) for k in ('wilson', 'twisted', 'none')}
    qs = [2*math.pi*n/N for n in PR.Q_MODES]

    def get(kind, content, link, T, n, key='h'):
        return next(r[key] for r in D[kind]['rows'] if r['content'] == content and r['link'] == link and r['T'] == T and r['n'] == n)

    def cyc(kind, link, T, n, key='h'):
        return next(r[key] for r in D[kind]['cycle'] if r['link'] == link and r['T'] == T and r['n'] == n)

    say(f"== F3-0 code checks (ring of {N} cells + 1 slot, th {TH}, rho {RHO}) ==")
    for k in D:
        c = D[k]['checks']
        say(f"   {k:8s}: plane wave of the kernel against the band, 3 ticks: {c['eigen']:.1e};  norm under mixed link unitaries: {c['unitary']:.1e};  "
            f"fractional cell (1, .., 1, g) at rest for g = 0, 0.3, 0.7, 1: {c['frac_rest']:.1e};  registered rule with the slot full at rest: {c['reg_full_rest']:.1e}")
    worst = max(max(D[k]['checks'].values()) for k in D)
    nerr = max(r['nerr'] for k in D for r in D[k]['rows'])
    say(f"   all <= 1e-10 (largest {worst:.1e}); |norm - 1| after every run <= {nerr:.1e}: {R.check('F3-0 code checks', worst <= 1e-10 and nerr <= 1e-9, 'mine')}")
    say("   Readings are per density at the new cell (x N).  h = energy rise over the wave before the birth (registered);  x = energy over the wave of the same winding on")
    say("   the final ring (added reading: h contains the reversible work of stretching the wave by one cell, -q v_g; x does not);  high = |E| > 0.55;  back = low band moving against q.")

    say("\n== F3-1 sudden link (the slot is linked from the first tick): what the slot holds; columns q = " + ', '.join(f'{q:.3g}' for q in qs) + " ==")
    for k in D:
        say(f"   -- {k} --")
        for content in ('empty', 'copy', 'mean', 'Y', 'iso26'):
            nb = get(k, content, 'sudden', 1, 0, 'norm_birth')
            say(f"   {content:6s} h:    " + ' '.join(f"{get(k, content, 'sudden', 1, n):+.3e}" for n in PR.Q_MODES) + f"    norm^2 after the birth map {nb:.9f}" + ('  (NOT an isometry)' if abs(nb - 1) > 1e-9 else ''))
            say(f"   {'':6s} x:    " + ' '.join(f"{get(k, content, 'sudden', 1, n, 'x'):+.3e}" for n in PR.Q_MODES))
            say(f"   {'':6s} high: " + ' '.join(f"{get(k, content, 'sudden', 1, n, 'high'):+.3e}" for n in PR.Q_MODES[:6]) + "   (q = 0.393: the wave itself is above 0.55)")
    G = ('wilson', 'twisted')
    he = [get(k, 'empty', 'sudden', 1, n) for k in G for n in PR.Q_MODES]
    hi = [get(k, 'empty', 'sudden', 1, n, 'high') for k in G for n in PR.Q_MODES[:6]]
    say(f"   M1 empty: h from {min(he):.3f} to {max(he):.3f} (in {PR.M1_H}), high at least {min(hi):.3f} (>= {PR.M1_HIGH}): "
        f"{R.check('M1 empty + sudden is hot at every q', PR.M1_H[0] <= min(he) and max(he) <= PR.M1_H[1] and min(hi) >= PR.M1_HIGH, 'mine')}")
    sl = {k: logslope([qs[i] for i in (2, 3, 4, 5)], [get(k, 'copy', 'sudden', 1, PR.Q_MODES[i]) for i in (2, 3, 4, 5)]) for k in G}
    slx = {k: logslope([qs[i] for i in (2, 3, 4, 5)], [get(k, 'copy', 'sudden', 1, PR.Q_MODES[i], 'x') for i in (2, 3, 4, 5)]) for k in G}
    z = max(abs(get(k, 'copy', 'sudden', 1, 0)) for k in G)
    say(f"   M2 copy: h at q = 0: {z:.1e} (<= {PR.M2_ZERO});  log-slope of |h| in q: {sl['wilson']:.2f}, {sl['twisted']:.2f} (registered {PR.M2_SLOPE});  of x: {slx['wilson']:.2f}, {slx['twisted']:.2f}: "
        f"{R.check('M2 copy + sudden: zero at rest and ~ q^2', z <= PR.M2_ZERO and all(PR.M2_SLOPE[0] <= s <= PR.M2_SLOPE[1] for s in sl.values()), 'mine')}")
    cq = [get(k, 'copy', 'sudden', 1, PR.Q_MODES[3], 'x')/qs[3]**2 for k in G]
    say(f"      x = {cq[0]:.2f} q^2 (wilson), {cq[1]:.2f} q^2 (twisted) at q = {qs[3]:.3g}; at q = {PR.Q_REAL:g}: {cq[0]*PR.Q_REAL**2:.0e}.  But the map multiplies the norm by 1 + 1/N.")
    for content in ('Y', 'iso26'):
        h0 = [get(k, content, 'sudden', 1, 0) for k in G]
        rat = [max(get(k, content, 'sudden', 1, n, 'x') for n in PR.Q_MODES[:6])/min(get(k, content, 'sudden', 1, n, 'x') for n in PR.Q_MODES[:6]) for k in G]
        say(f"   M3 {content}: h at q = 0: {h0[0]:.4f}, {h0[1]:.4f} (>= {PR.M3_FLOOR});  x over q <= 0.1 varies by a factor {rat[0]:.2f}, {rat[1]:.2f} (< {PR.M3_FACTOR}): "
            f"{R.check(f'M3 {content} split is hot at rest', min(h0) >= PR.M3_FLOOR and max(rat) < PR.M3_FACTOR, 'mine')}")
    R.data['sudden'] = {k: {c: dict(h=[get(k, c, 'sudden', 1, n) for n in PR.Q_MODES], x=[get(k, c, 'sudden', 1, n, 'x') for n in PR.Q_MODES], high=[get(k, c, 'sudden', 1, n, 'high') for n in PR.Q_MODES])
                            for c in ('empty', 'copy', 'mean', 'Y', 'iso26')} for k in D}

    say("\n== F3-2 ramped links; rows T = " + ', '.join(str(T) for T in PR.T_LIST) + "; columns q as above ==")
    ramp = {}
    for k in D:
        for content, link in (('copy', 'reg'), ('empty', 'reg'), ('empty', 'frac')):
            say(f"   -- {k}: slot {content}, link '{link}' --")
            for key in ('x', 'high', 'back'):
                for T in PR.T_LIST:
                    v = [get(k, content, link, T, n, key) for n in PR.Q_MODES]
                    ramp[f'{k}|{content}|{link}|{key}|{T}'] = v
                    say(f"   {key:5s} T {T:<5d}: " + ' '.join(f"{y:+.3e}" for y in (v[:6] if key == 'high' else v)))
    R.data['ramp'] = ramp
    R.data['q'] = qs
    z = max(abs(get(k, 'copy', 'reg', T, 0)) for k in G for T in PR.T_LIST)
    n98 = PR.Q_MODES[5]
    gr = [(get(k, 'copy', 'reg', 256, n98, 'back') + get(k, 'copy', 'reg', 256, n98, 'high'))/max(get(k, 'copy', 'reg', 16, n98, 'back') + get(k, 'copy', 'reg', 16, n98, 'high'), 1e-300) for k in G]
    say(f"   M4 copy + registered ramp: h at q = 0 at most {z:.1e} (<= {PR.M4_ZERO});  at q = 0.098 scattered weight (back + high) at T = 256 over T = 16: {gr[0]:.1f}, {gr[1]:.1f} (>= {PR.M4_GROWTH}): "
        f"{R.check('M4 born full + slow ramp: exact at rest, worse when slower for moving matter', z <= PR.M4_ZERO and min(gr) >= PR.M4_GROWTH, 'mine')}")
    hi7 = [get(k, 'empty', 'reg', 1024, 0, 'high') for k in G]
    say(f"   M7 empty + registered ramp, T = 1024, q = 0: high = {hi7[0]:.3f}, {hi7[1]:.3f} (>= {PR.M7_HIGH}): {R.check('M7 empty + registered ramp stays hot', min(hi7) >= PR.M7_HIGH, 'mine')}")
    Tf = [T for T in PR.T_LIST if T >= 64]
    s5 = {k: logslope(Tf, [get(k, 'empty', 'frac', T, 0) for T in Tf]) for k in D}
    h1024 = {k: get(k, 'empty', 'frac', 1024, 0, 'high') for k in D}
    n24 = PR.Q_MODES[4]
    grow = {k: (abs(get(k, 'empty', 'frac', 1024, n24, 'x')), abs(get(k, 'empty', 'frac', 64, n24, 'x'))) for k in D}
    qe = {k: logslope([qs[i] for i in (3, 4, 5)], [get(k, 'empty', 'frac', 256, PR.Q_MODES[i]) - get(k, 'empty', 'frac', 256, 0) for i in (3, 4, 5)]) for k in D}
    qx = {k: logslope([qs[i] for i in (3, 4, 5)], [abs(get(k, 'empty', 'frac', 256, PR.Q_MODES[i], 'x') - get(k, 'empty', 'frac', 256, 0, 'x')) + 1e-300 for i in (3, 4, 5)]) for k in D}
    say("   M5 empty + fractional cell (the candidate):")
    say(f"      q = 0: h(T) = " + ';  '.join(f"{k}: " + ', '.join(f'{get(k, "empty", "frac", T, 0):.3e}' for T in PR.T_LIST) for k in D))
    say(f"      log-slope of h in T (64 .. 1024): " + ', '.join(f"{k} {s5[k]:.2f}" for k in D) + f" (<= {PR.M5_SLOPE} registered for the gadget ticks): "
        f"{R.check('M5 fractional cell: heat at rest falls as T^-1.5 or faster', all(s5[k] <= PR.M5_SLOPE for k in G), 'mine')}")
    say(f"      high at T = 1024, q = 0: " + ', '.join(f"{k} {h1024[k]:.2e}" for k in D) + f" (<= {PR.M5_HIGH}): {R.check('M5 fractional cell: no weight above the low band at T = 1024', all(h1024[k] <= PR.M5_HIGH for k in G), 'mine')}")
    say(f"      q = 0.0245: |x| at T = 1024 against T = 64: " + ', '.join(f"{k} {grow[k][0]:.2e} / {grow[k][1]:.2e}" for k in D) + f" (not more than {PR.M5_GROW} x): "
        f"{R.check('M5 fractional cell: not worse when slower for moving matter', all(grow[k][0] <= PR.M5_GROW*grow[k][1] + 1e-6 for k in G), 'mine')}")
    say(f"      q-dependence at T = 256, |h(q) - h(0)| ~ q^p for q = 6e-3 .. 0.098: p = " + ', '.join(f"{k} {qe[k]:.2f}" for k in D) + f" (>= {PR.M5_QEXP});  the same for x: " + ', '.join(f"{k} {qx[k]:.2f}" for k in D)
        + f": {R.check('M5 fractional cell: q-dependent part falls as q^1.5 or faster', all(qe[k] >= PR.M5_QEXP for k in G), 'mine')}")
    R.data['frac_fit'] = dict(T_slope=s5, high1024=h1024, q_exp_h=qe, q_exp_x=qx)

    say("\n== F3-3 closed cycle with an empty slot (linked in over T, out over T, slot removed): what is irreversible ==")
    cy = {}
    for k in D:
        for link in ('frac', 'reg'):
            say(f"   -- {k}, link '{link}' --")
            for key in ('h', 'left', 'high', 'back'):
                for T in PR.T_LIST:
                    v = [cyc(k, link, T, n, key) for n in PR.Q_MODES]
                    cy[f'{k}|{link}|{key}|{T}'] = v
                    say(f"   {key:5s} T {T:<5d}: " + ' '.join(f"{y:+.3e}" for y in (v[:6] if key == 'high' else v)))
    R.data['cycle'] = cy
    lf = max(cyc(k, 'frac', T, n, 'left') for k in G for T in Tf for n in PR.Q_MODES)
    ok6 = all(abs(cyc(k, 'frac', T, n)) <= PR.M6_FACTOR*abs(get(k, 'empty', 'frac', T, n, 'x')) + 1e-6 for k in G for T in Tf for n in PR.Q_MODES)
    say(f"   M6 fractional cell: left in the removed slot at T >= 64 at most {lf:.1e} (<= {PR.M6_LEFT}); |h_cycle| <= 3 |x_one way| + 1e-6 everywhere: "
        f"{R.check('M6 closed cycle: slot leaves empty, heat of the order of one move', lf <= PR.M6_LEFT and ok6, 'mine')}")
    sc = {k: logslope(Tf, [abs(cyc(k, 'frac', T, 0)) for T in Tf]) for k in D}
    say(f"      irreversible heat at q = 0 against T (64 .. 1024): log-slopes " + ', '.join(f"{k} {sc[k]:.2f}" for k in D))

    rat8 = []
    for content, link, T in (('empty', 'sudden', 1), ('Y', 'sudden', 1), ('iso26', 'sudden', 1), ('empty', 'frac', 256)):
        g = [get(k, content, link, T, 0) for k in G]
        u = get('none', content, link, T, 0)
        rat8.append(max(u/min(g), max(g)/u))
        say(f"   M8 no gadget against gadget ticks, q = 0, {content} + {link} (T {T}): h = {u:.3e} against {g[0]:.3e}, {g[1]:.3e}")
    say(f"      largest ratio {max(rat8):.2f} (< {PR.M8_FACTOR}): {R.check('M8 the ordering of rules does not depend on the gadget', max(rat8) < PR.M8_FACTOR, 'mine')}")

    say("\n== F3-4 verdict by the registered rule, and the Earth-heating arithmetic ==")
    ver = {}
    for k in D:
        Tfit, hfit = Tf, [cyc(k, 'frac', T, 0) for T in Tf]
        p = -logslope(Tfit, hfit)
        A = abs(hfit[-1])*Tfit[-1]**p
        Tneed = (A/PR.EARTH_H_MAX)**(1/p) if p > 0 else float('inf')
        qpart = max(abs(cyc(k, 'frac', 1024, PR.Q_MODES[i]) - cyc(k, 'frac', 1024, 0)) for i in (1, 2))
        qexp = logslope([qs[i] for i in (3, 4, 5)], [abs(cyc(k, 'frac', 256, PR.Q_MODES[i]) - cyc(k, 'frac', 256, 0)) + 1e-300 for i in (3, 4, 5)])
        qgrow = abs(cyc(k, 'frac', 1024, n24) - cyc(k, 'frac', 1024, 0))/max(abs(cyc(k, 'frac', 64, n24) - cyc(k, 'frac', 64, 0)), 1e-300)
        ver[k] = dict(p=p, A=A, T_need=Tneed, q_exp=qexp, q_growth=qgrow, q_small=qpart)
        say(f"   {k:8s} empty slot + fractional cell: irreversible heat (closed cycle, q = 0) = {A:.2g} T^-{p:.2f}  ->  below {PR.EARTH_H_MAX:g} for T >= {Tneed:.1e} ticks "
            f"(available {PR.EARTH_TICKS:g});  q-part at T = 256 ~ q^{qexp:.2f};  at q = 0.0245 the q-part at T = 1024 is {qgrow:.2g} x that at T = 64")
    R.data['verdict'] = ver
    okv = all(ver[k]['p'] > 0 and ver[k]['T_need'] < PR.EARTH_TICKS and ver[k]['q_exp'] >= 1.5 and ver[k]['q_growth'] <= 2.0 for k in G)
    say(f"   (i) isometry: yes (unitary on the ring with the slot);  (ii) power law reaching the bound within the available ticks;  (iii) q-part ~ q^1.5 or faster, not growing with T:")
    say(f"   P2 a rule whose irreversible excitation falls with q and with T (both gadget ticks): {R.check('P2 a cold birth rule exists (1D)', okv)}")
    say("   ADDED after the first run (results/f3_ring_firstrun.txt): the q-part of the closed-cycle heat, h_cycle(q) - h_cycle(0), and the coin-angle dependence")
    for k in G:
        qp = {T: [cyc(k, 'frac', T, n) - cyc(k, 'frac', T, 0) for n in PR.Q_MODES[1:]] for T in (64, 256, 1024)}
        say(f"   {k:8s} q-part at T = 64, 256, 1024 (q = {', '.join(f'{q:.3g}' for q in qs[1:])}):")
        for T in (64, 256, 1024):
            say(f"      T {T:<5d}: " + ' '.join(f"{y:+.3e}" for y in qp[T]) + f"    log-slope in q: {logslope(qs[1:4], qp[T][:3]):.2f} (q <= 6e-3), {logslope(qs[4:], qp[T][3:]):.2f} (q >= 0.0245)")
        tex = logslope([64, 256, 1024], [qp[T][0] for T in (64, 256, 1024)])
        tex_hi = logslope([64, 256, 1024], [qp[T][4] for T in (64, 256, 1024)])
        c2 = qp[1024][0]/qs[1]**2*1024**(-tex)
        ver[k]['q2_coef'], ver[k]['q2_T_exp'] = c2, tex
        say(f"      small q: q-part = {c2:.1f} q^2 T^{tex:.2f}  (q = {qs[1]:.3g}; at q = {qs[5]:.3g} it falls as T^{tex_hi:.2f});  at q = {PR.Q_REAL:g} and T = {ver[k]['T_need']:.1e}: {c2*PR.Q_REAL**2*ver[k]['T_need']**tex:.0e}")
    say("      reading: the q-part follows the wave's kinetic energy (q^2 below the coin angle, q above it) and falls with T: no 'slower is worse'.")
    ts = {}
    for k in G:
        rows = D[k].get('theta_scan', [])
        for th in sorted({r['th'] for r in rows}, reverse=True):
            v = [next(r for r in rows if r['th'] == th and r['T'] == T) for T in PR.T_LIST]
            sl_ = logslope(Tf, [abs(x['h']) for x in v if x['T'] in Tf])
            ts[f'{k}|{th}'] = dict(h=[x['h'] for x in v], left=[x['left'] for x in v], slope=sl_)
            say(f"   {k:8s} th {th:<9g}: closed-cycle heat at rest, T = {', '.join(str(T) for T in PR.T_LIST)}: " + ', '.join(f"{x['h']:.3e}" for x in v) + f";  log-slope (64 .. 1024) {sl_:.2f};  left at T = 1024: {v[-1]['left']:.1e}")
    R.data['theta_scan'] = ts
    if ts:
        hh = {th: ts[f'wilson|{th}']['h'][-1] for th in (0.2, 0.05, 0.0125, 0.003125)}
        say(f"      at T = 1024 the heat goes as th^{logslope(list(hh), list(hh.values())):.2f} over th = 0.2 .. 0.003: a smaller coin angle is colder at fixed T, so th = 0.05 is the conservative case for a nucleon.")
    say("   The other rules by the same test:  empty + sudden or + registered ramp: hot at every q and T (fails ii);  copy / mean: cold as q^2 when sudden but not isometries")
    say("   (fail i), and with the registered ramp moving matter scatters more the slower the ramp (fails iii);  Y and rule-26 splits: isometries, hot at rest (fail ii).")
    R.close()


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run_kind(sys.argv[2])
    else:
        report()
