"""Item A, stage 1: radial chain of unit cells with discrete births, and the rerun of Test 3.  G = c = 1, cell = 1.

Chain: cell k is the shell between radii k and k+1 (area of face k: 4 pi k^2).  Per cell: T-level deviation nu and
tally D; per face: link current j (the pull per unit mass).  Static-mesh transport (first order, as sim_edge item 3):
    j  += dt * ( -(nu_k - nu_{k-1}) )            nu += dt * ( -div j - source )            D += dt * nu
A bound body is a fixed mass profile in cell units (it does not grow with the mesh).
Births: every cell has a phase; it splits in two each time log2(a) passes (integer + phase); both children keep the
phase.  A split at cell m inserts a cell: everything outside moves out by one cell (the chain's version of the
transverse splits those shells undergo).  What is inherited at a split is the rule under test:
    children copy nu and D; faces that move out keep their current ('copy all') or share it among the new parallel
    links, x (k/(k+1))^2 ('shared'); the new inner face gets the flux-interpolated current.
    (a) relax:   every tick each link current moves a fraction q towards minus the tally difference across it
    (b) fixed:   the tally of a cell that moves out one place is multiplied by r_k/r_{k+1} (the chain's smooth
                 version of "2^(-1/3) per bisection"); the per-cell-clock version is built separately
    (c) diffuse: every tick the tally moves by q * div(e), e = j + grad D
Run: python3 chain.py  -> results/itemA_chain.json, .txt, itemA_chain_curves.npz
"""
import json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, ROOT)
import thresholds as TH


def load_shells():
    """sim_edge/item3/shells.py imports its own thresholds module under the same name; load it without mixing them up"""
    mine = sys.modules.pop('thresholds')
    sys.path.insert(0, os.path.join(ROOT, '..', 'sim_edge', 'item3'))
    try:
        import shells
    finally:
        sys.path.remove(os.path.join(ROOT, '..', 'sim_edge', 'item3'))
        while os.path.join(os.path.dirname(os.path.abspath(shells.__file__)), '..') in sys.path:
            sys.path.remove(os.path.join(os.path.dirname(os.path.abspath(shells.__file__)), '..'))
        sys.modules['thresholds'] = mine
    return shells

FOURPI = 4*math.pi
T_START = time.time(); LINES = []


def say(s=''):
    LINES.append(s); print(s, flush=True)


SEEDS = tuple(TH.SEED + 11*i for i in range(12))
RULES = {'copy all': dict(beta=0, relax=0, diff=0, fixed=False),
         'shared+copied': dict(beta=2, relax=0, diff=0, fixed=False),
         'relax': dict(beta=2, relax=TH.A_Q, diff=0, fixed=False),
         'fixed': dict(beta=2, relax=0, diff=0, fixed=True),
         'diffuse': dict(beta=2, relax=0, diff=TH.A_Q, fixed=False)}


class Chain:
    def __init__(self, rule, K0, sigma_b, T0=None, dt=0.5, seed=TH.SEED, tally_scale=1.0, kmax=None):
        self.r = RULES[rule]; self.rule = rule; self.dt = dt; self.T0 = T0; self.t = T0 if T0 else 0.0
        self.K = K0; self.KM = kmax or 3*K0
        k = np.arange(self.KM + 1, dtype=float)
        self.A = FOURPI*k*k; self.V = FOURPI/3*((k[1:])**3 - k[:-1]**3)
        x = k/sigma_b
        self.Menc = np.array([math.erf(v/math.sqrt(2)) for v in x]) - math.sqrt(2/math.pi)*x*np.exp(-x*x/2)   # M = 1
        self.S = FOURPI*np.diff(self.Menc)/self.V                # source per unit volume (x 4 pi)
        self.jN = np.zeros(self.KM + 1); self.jN[1:] = -self.Menc[1:]/k[1:]**2
        self.j = self.jN[:K0 + 1].copy(); self.nu = np.zeros(K0)
        self.D = tally_scale*(self._potential(self.j) - 1.0/K0)   # zero of the tally at infinity (M = 1)
        rng = np.random.default_rng(seed)
        self.fire = rng.random(K0)                               # log2(a) at which each cell next splits
        self.births = 0

    @staticmethod
    def _potential(j):
        jc = 0.5*(j[1:] + j[:-1])
        return np.cumsum(jc[::-1])[::-1] - 0.5*jc

    def a(self):
        return (self.t/self.T0)**(2/3.0) if self.T0 else 1.0

    def _split(self, m):
        K = self.K; r = self.r
        k = np.arange(m + 1, K + 1, dtype=float)                 # faces that move out (old index)
        jm = self.j[m + 1:]*((k/(k + 1))**r['beta'])
        jin = 0.5*(self.j[m]*self.A[m] + jm[0]*self.A[m + 2])/self.A[m + 1]
        self.j = np.concatenate([self.j[:m + 1], [jin], jm])
        self.nu = np.insert(self.nu, m + 1, self.nu[m])
        Dn = np.insert(self.D, m + 1, self.D[m])
        if r['fixed']:
            kk = np.arange(m + 1, K + 1, dtype=float)            # new index of the cells that moved (old kk-1)
            Dn[m + 1:] *= (kk - 0.5)/(kk + 0.5)
        self.D = Dn
        self.fire[m] += 1.0; self.fire = np.insert(self.fire, m + 1, self.fire[m])
        self.K += 1; self.births += 1

    def step(self):
        dt = self.dt; K = self.K; r = self.r
        if self.T0:
            la = math.log2(self.a())
            due = np.nonzero(self.fire <= la)[0]
            for m in due[::-1]:
                if self.K < self.KM - 1:
                    self._split(int(m))
            K = self.K
        j, nu, D = self.j, self.nu, self.D
        j[1:K] -= dt*(nu[1:] - nu[:-1])
        if r['relax'] or r['diff']:
            e = np.zeros(K + 1); e[1:K] = j[1:K] + (D[1:] - D[:-1])
            if r['relax']:
                j[1:K] -= r['relax']*dt*e[1:K]
        j[0] = 0.0; j[K] = self.jN[K] + nu[K - 1]                # static field plus outgoing wave
        A = self.A[:K + 1]; V = self.V[:K]
        nu += dt*(-(A[1:]*j[1:] - A[:-1]*j[:-1])/V - self.S[:K])
        D += dt*nu
        if r['diff']:
            D += r['diff']*dt*(A[1:]*e[1:] - A[:-1]*e[:-1])/V
        self.t += dt

    def G(self, rr, w=8):
        """(pull from the current, pull from the tally gradient) x r^2 / M, averaged over faces rr-w .. rr+w-1
        (a single face aliases the staircase that copying leaves: see AMENDMENTS in thresholds.py)"""
        f = np.arange(rr - w, rr + w)                            # an even number of faces
        return (float(np.mean(-self.j[f]*f*f/self.Menc[f])), float(np.mean((self.D[f] - self.D[f - 1])*f*f/self.Menc[f])))


def grow(rule, T0, cfg=TH.A_CH, every=40, seed=TH.SEED):
    c = Chain(rule, cfg['K0'], cfg['sigma_body'], T0, cfg['dt'], seed=seed)
    rows = []; n = 0
    while True:
        a = c.a()
        if n % every == 0 or a >= cfg['a_end']:
            rows.append([c.t, a, c.K] + [v for rr in cfg['read_r'] for v in c.G(rr)])
        if a >= cfg['a_end']:
            break
        c.step(); n += 1
    return np.array(rows), c


def relax_time(rule, radii=(20, 40, 80), K0=300, sigma_b=TH.A_CH['sigma_body']):
    """static chain; the tally starts twice too large; time for the tally-read pull at r to come half way back"""
    c = Chain(rule, K0, sigma_b, None, TH.A_CH['dt'], tally_scale=2.0)
    out = {}; tmax = 60000
    while len(out) < len(radii) and c.t < tmax:
        c.step()
        for rr in radii:
            if rr not in out and c.G(rr)[1] - 1 < 0.5:
                out[rr] = c.t
    return out


def main():
    out = {}; cfg = TH.A_CH; rr = cfg['read_r']
    Hr = lambda T0, a, r: (2/3.0)/(T0*a**1.5)*r
    curves = {}
    say("== A1. radial chain with discrete births: a bound body while its surroundings grow by a factor 2 ==")
    say(f"   {cfg['K0']} cells -> about {2*cfg['K0']}; body width {cfg['sigma_body']} cells; read at r = {rr} cells; growth rates 4x apart (T0 = {cfg['T0_fast']:g}, {cfg['T0_slow']:g} ticks)")
    say("   rule            rate | at a = 2: pull from current, from tally (r = 40 / 80 / 160)        | mean tally/true, a in [1.5,2] | d ln G_tally/d ln a (r = 80) | mean tally/current - 1 (r = 80)")
    res = {}
    for rule in ('copy all', 'shared+copied', 'relax', 'fixed', 'diffuse'):
        for rate, T0 in (('fast', cfg['T0_fast']), ('slow', cfg['T0_slow'])):
            if rule in ('copy all', 'shared+copied', 'fixed') and rate == 'slow':
                continue
            t1 = time.time(); h, c = grow(rule, T0)
            a = h[:, 1]; sel = a >= 1.5
            Gc = h[:, 3::2]; Gt = h[:, 4::2]
            seeds = []
            if rule in ('relax', 'diffuse'):                     # births are random-phase events: average over seeds
                for sd in (SEEDS if rule == 'relax' else SEEDS[:4]):
                    hs = h if sd == TH.SEED else grow(rule, T0, seed=sd)[0]
                    ss = hs[:, 1] >= 1.5
                    seeds.append([[float(np.polyfit(np.log(hs[ss, 1]), hs[ss, 4 + 2*i], 1)[0]) for i in range(3)],
                                  [float((hs[ss, 4 + 2*i]/hs[ss, 3 + 2*i]).mean() - 1) for i in range(3)]])
            d = dict(births=c.births, K_end=c.K, steps=len(h), seconds=time.time() - t1, T0=T0,
                     Gc_end=[float(Gc[-40:, i].mean()) for i in range(3)], Gt_end=[float(Gt[-40:, i].mean()) for i in range(3)],
                     Gt_mean=[float(Gt[sel, i].mean()) for i in range(3)], Gc_mean=[float(Gc[sel, i].mean()) for i in range(3)],
                     drift=[float(np.polyfit(np.log(a[sel]), np.log(np.abs(Gt[sel, i]) + 1e-300), 1)[0]) for i in range(3)],
                     drift_lin=[float(np.polyfit(np.log(a[sel]), Gt[sel, i], 1)[0]) for i in range(3)],
                     mismatch=[float((Gt[sel, i]/Gc[sel, i]).mean() - 1) for i in range(3)],
                     Hr_mid=[float(Hr(T0, 1.75, r)) for r in rr])
            if seeds:
                sa = np.array(seeds)                             # seed, (drift, mismatch), radius
                d['drift_lin'] = sa[:, 0].mean(0).tolist(); d['mismatch'] = sa[:, 1].mean(0).tolist()
                d['rms_fluct'] = [float(np.std(Gt[sel, i])) for i in range(3)]; d['n_seeds'] = len(sa)
                d['drift_sem'] = (sa[:, 0].std(0, ddof=1)/math.sqrt(len(sa))).tolist(); d['mismatch_sem'] = (sa[:, 1].std(0, ddof=1)/math.sqrt(len(sa))).tolist()
            res[f'{rule} | {rate}'] = d; curves[f'{rule} | {rate}'] = h
            say(f"   {rule:15s} {rate:4s} | current {d['Gc_end'][0]:.4f} / {d['Gc_end'][1]:.4f} / {d['Gc_end'][2]:.4f}   tally {d['Gt_end'][0]:.4f} / {d['Gt_end'][1]:.4f} / {d['Gt_end'][2]:.4f} | "
                f"{d['Gt_mean'][0]:.4f} / {d['Gt_mean'][1]:.4f} / {d['Gt_mean'][2]:.4f}      | {d['drift_lin'][1]:+.3e}"
                + (f" +- {d['drift_sem'][1]:.1e}" if seeds else '          ') + f"      | {d['mismatch'][1]:+.3e}" + (f" +- {d['mismatch_sem'][1]:.1e} ({len(seeds)} seeds)" if seeds else ''))
    out['grow'] = res

    # ---- ablations against the pre-registered values
    say("\n   pre-registered ablations (no relaxation), tally-read G at a = 2, r = 80:")
    abl = {}
    for rule, pred in TH.A_ABL_G.items():
        g = res[f'{rule} | fast']['Gt_end'][1]; ok = abs(g - pred) <= TH.A_ABL_TOL
        abl[rule] = dict(G_tally=g, predicted=pred, as_predicted=bool(ok), drift_lin=res[f'{rule} | fast']['drift_lin'][1])
        say(f"     {rule:15s}: {g:.3f} (predicted {pred:.1f}) -> {'as predicted: FAILS' if ok else 'NOT as predicted'};  d G/d ln a = {res[f'{rule} | fast']['drift_lin'][1]:+.2f}")
    out['ablations'] = abl

    # ---- scaling with H and r, extrapolation to the lunar orbit
    H_real, r_real = 2.2e-18*5.39e-44, 3.844e8/1.616e-35        # per Planck tick; Moon in Planck cells
    say("\n== A2. how drift and mismatch scale; extrapolation to the Moon's orbit (H0 r/c = %.1e) ==" % TH.A_MOON_HR)
    say("   limits: |d ln G/d ln a| <= %.1e (lunar ranging, 2 sigma), |tally/current - 1| <= %.1e (Galileo redshift test)" % (TH.A_DLNG_DLNA_MAX, TH.A_MISMATCH_MAX))
    scal = {}
    f, s = res['relax | fast'], res['relax | slow']
    say(f"   (a) on the chain (discrete births, {f['n_seeds']} seeds): mismatch at r = 80: fast {f['mismatch'][1]:+.2e} +- {f['mismatch_sem'][1]:.1e}, slow {s['mismatch'][1]:+.2e} +- {s['mismatch_sem'][1]:.1e};"
        f" paper value H/kappa: {(2/3.0)/(cfg['T0_fast']*1.75**1.5)/TH.A_Q:+.2e}, {(2/3.0)/(cfg['T0_slow']*1.75**1.5)/TH.A_Q:+.2e}")
    say(f"       drift at r = 80: fast {f['drift_lin'][1]:+.2e} +- {f['drift_sem'][1]:.1e}, slow {s['drift_lin'][1]:+.2e} +- {s['drift_sem'][1]:.1e};  rms fluctuation of the tally-read pull: fast {f['rms_fluct'][1]:.1e}, slow {s['rms_fluct'][1]:.1e}")
    say("       the seed noise is too large to measure a power of H on the chain; the power is measured below with smooth creation")
    scal['relax chain'] = dict(mismatch_fast=f['mismatch'], mismatch_fast_sem=f['mismatch_sem'], mismatch_slow=s['mismatch'], mismatch_slow_sem=s['mismatch_sem'],
                               drift_fast=f['drift_lin'], drift_fast_sem=f['drift_sem'], drift_slow=s['drift_lin'], drift_slow_sem=s['drift_sem'],
                               rms_fast=f['rms_fluct'], rms_slow=s['rms_fluct'], geff_ok=bool(all(abs(v - 1) <= TH.A_GEFF_TOL for v in f['Gt_mean'] + s['Gt_mean'])))
    f, s = res['diffuse | fast'], res['diffuse | slow']
    pH = math.log(abs(f['mismatch'][1])/abs(s['mismatch'][1]))/math.log(4); pr = float(np.polyfit(np.log(rr), np.log(np.abs(s['mismatch'])), 1)[0])
    H_sim = (2/3.0)/(cfg['T0_slow']*1.75**1.5)
    mM = min(1.0, abs(s['mismatch'][1])*(H_real/H_sim)**min(pH, 1.0)*(r_real/80.0)**pr)
    gok = all(abs(v - 1) <= TH.A_GEFF_TOL for v in f['Gt_mean'] + s['Gt_mean'])
    scal['diffuse chain'] = dict(pH_mismatch=pH, pr_mismatch=pr, mismatch_slow=s['mismatch'], mismatch_moon=mM, geff_ok=bool(gok), passes=bool(gok and mM <= TH.A_MISMATCH_MAX))
    say(f"   (c) on the chain: mismatch at r = 80: fast {f['mismatch'][1]:+.2e}, slow {s['mismatch'][1]:+.2e}: power of H {pH:.2f}, power of r {pr:.2f} -> at the Moon (Planck cells): {mM:.1g} (saturated): "
        f"G within 3%: {'yes' if gok else 'NO'}; FAIL")

    # smooth creation (sim_edge shells, subclassed), bound body, two cell sizes 4x apart at the same H: H x tick and H x r both change 4x
    SH = load_shells()

    class ShellsRelax(SH.Shells):
        q = 0.0

        def step(self, dt):
            super().step(dt)
            if self.q and self.variant != 'dens':
                K = self.K
                self.j[1:K] -= self.q*(self.j[1:K] + (self.D[1:] - self.D[:-1])/(self.rc[1:] - self.rc[:-1]))
    say("   (a) with smooth creation (shells of sim_edge item 3 + relaxation), bound body, read 10 body radii out, a = 1 -> 2:")
    say("       inheritance        cells per Hubble length | mean tally/true | mismatch (a in [1.5,2])  paper H/kappa | drift d G/d ln a")
    sm = {}
    for iname, inh, sgn in (('shared current, copied tally', (0, 2, 0), +1), ('copy everything', (0, 0, 0), -1)):
        for rate, sig in (('fast', 0.01), ('slow', 0.0025)):
            S = ShellsRelax('ok', inh, 'R1', static_mass=(1e-9, 0.2*sig), sigma=sig, cells_per_sigma=30, nsig=7); S.q = TH.A_Q/2; S.fstar = 60
            h = S.run(2.0, record_every=50)
            gj = -h[:, 6]*h[:, 8]**2/h[:, 7]; gD = (h[:, 9]/h[:, 10])*h[:, 8]**2/h[:, 7]; a = h[:, 1]; sel = a > 1.5
            mis = float((gD[sel]/gj[sel]).mean() - 1); dr = float(np.polyfit(np.log(a[sel]), gD[sel], 1)[0])
            dt_mid = 0.5*(sig/30)*1.75; Hm = (2/3.0)/1.75**1.5
            sm[f'{iname} | {rate}'] = dict(mismatch=mis, drift=dr, Gt_mean=float(gD[sel].mean()), H_dt=Hm*dt_mid, paper=sgn*Hm*dt_mid/(TH.A_Q/2))
            say(f"       {iname:28s} {rate}: {1.5/(sig/30):8.0f}       | {gD[sel].mean():.5f}         | {mis:+.3e}             {sgn*Hm*dt_mid/(TH.A_Q/2):+.3e}  | {dr:+.3e}")
    for iname in ('shared current, copied tally', 'copy everything'):
        f, s = sm[f'{iname} | fast'], sm[f'{iname} | slow']
        pm = math.log(abs(f['mismatch']/s['mismatch']))/math.log(4); pd = math.log(abs(f['drift']/s['drift']))/math.log(4)
        mM = abs(s['mismatch'])*(H_real/s['H_dt'])**min(pm, 1.0); dM = abs(s['drift'])*(H_real/s['H_dt'])**min(pd, 1.0)
        gok = abs(f['Gt_mean'] - 1) <= TH.A_GEFF_TOL and abs(s['Gt_mean'] - 1) <= TH.A_GEFF_TOL
        ok = gok and min(pm, pd) >= TH.A_SCALE_P_MIN and dM <= TH.A_DLNG_DLNA_MAX and mM <= TH.A_MISMATCH_MAX
        scal[f'relax smooth | {iname}'] = dict(fast=f, slow=s, pH_mismatch=pm, pH_drift=pd, mismatch_moon=mM, drift_moon=dM, geff_ok=bool(gok), passes=bool(ok))
        say(f"       {iname}: power of H: mismatch {pm:.2f}, drift {pd:.2f} (needed >= {TH.A_SCALE_P_MIN}); extrapolated to H0 x Planck tick = {H_real:.1e}: "
            f"mismatch {mM:.1e}, drift {dM:.1e} -> {'PASS' if ok else 'FAIL'}")
    out['scaling'] = scal

    # ---- relaxation time against radius (static chain)
    say("\n== A3. relaxation time of a tally that starts twice too large, static chain ==")
    rel = {}
    for rule in ('relax', 'diffuse', 'shared+copied'):
        tt = relax_time(rule)
        if len(tt) == 3:
            p = float(np.polyfit(np.log(list(tt.keys())), np.log(list(tt.values())), 1)[0])
        else:
            p = None
        rel[rule] = dict(times={str(k): v for k, v in tt.items()}, exponent=p)
        if rule in TH.A_RELAX_EXP:
            okp = p is not None and abs(p - TH.A_RELAX_EXP[rule]) <= TH.A_RELAX_EXP_TOL
            say(f"   {rule:14s}: half-way times at r = 20, 40, 80: {[round(v, 1) for v in tt.values()]} ticks -> exponent {p:.2f} (pre-registered {TH.A_RELAX_EXP[rule]:.1f} +- {TH.A_RELAX_EXP_TOL}): "
                f"{'as predicted' if okp else 'NOT as predicted'}; needed <= {TH.A_RELAX_EXP_MAX}: {'PASS' if p <= TH.A_RELAX_EXP_MAX else 'FAIL'}")
            rel[rule]['as_predicted'] = bool(okp); rel[rule]['passes'] = bool(p <= TH.A_RELAX_EXP_MAX)
        else:
            say(f"   {rule:14s}: {'never relaxes within 60000 ticks' if not tt else tt} (the mismatch is remembered)")
    out['relaxation'] = rel

    # ---- (b) with per-cell clocks, by construction
    say("\n== A4. rule (b), fixed 2^(-1/3) per bisection ==")
    fb = res['fixed | fast']
    say(f"   smooth version (exact by construction): tally-read G at a = 2: {fb['Gt_end'][1]:.4f}; drift {fb['drift_lin'][1]:+.2e}")
    rng = np.random.default_rng(TH.SEED + 1); K = 800; ph = np.repeat(rng.random(K//2), 2)     # siblings share a phase
    k = np.arange(K) + 0.5; Dn = -1.0/k
    spur = []
    for la in np.linspace(0.05, 0.95, 19):                       # one generation, phases of log2(a)
        u = np.floor(3*(la - ph) + 3) - 3*la                     # own bisections done minus the smooth count
        Db = Dn*2.0**(-u/3.0); g = np.diff(Db)[60:100]; gN = np.diff(Dn)[60:100]
        spur.append(np.sqrt(np.mean((g - gN)**2))/np.mean(np.abs(gN)))
    sp = float(np.mean(spur)); okb = sp >= TH.A_B_SPURIOUS_MIN
    say(f"   per-cell clocks with phases (constructed, not simulated): rms spurious pull / Newtonian pull at r = 60..100: {sp:.1f} "
        f"(pre-registered >= {TH.A_B_SPURIOUS_MIN:g}): {'as predicted: FAILS as a local rule' if okb else 'NOT as predicted'}")
    out['fixed_rule'] = dict(smooth_G=fb['Gt_end'][1], smooth_drift=fb['drift_lin'][1], percell_spurious_ratio=sp, fails_locally=bool(okb))

    # ---- rerun of Test 3 with relaxation
    say("\n== A5. rerun of Test 3 (sim_edge item 3 shells, subclassed): lump growth read from the tally gradient ==")
    lin = lambda a: 0.6*a + 0.4*a**-1.5
    t3 = {}
    runs = [('(a) copy everything + relaxation', (0, 0, 0), 'R2', TH.A_Q/2, None),
            ('(a) shared current + copied tally + relaxation', (0, 2, 0), 'R2', TH.A_Q/2, None),
            ('(a) shared current + copied tally + relaxation, pull from current', (0, 2, 0), 'R1', TH.A_Q/2, None),
            ('copy everything, no relaxation', (0, 0, 0), 'R2', 0.0, TH.A_T3_ABL['copy everything, no relaxation']),
            ('shared current + copied tally, no relaxation', (0, 2, 0), 'R2', 0.0, TH.A_T3_ABL['shared current + copied tally, no relaxation'])]
    for name, inh, rd, q, pexp in runs:
        S = ShellsRelax('ok', inh, rd); S.q = q
        h = S.run(10.0); a = h[:, 1]; d = h[:, 2]
        good = np.isfinite(d) & (np.abs(d) < 0.5); a, d = a[good], d[good]
        ratio = d[-1]/d[0]; p, _ = SH.fit_growth(a, d, -1.5)
        if pexp is None:
            ok = abs(ratio/lin(a[-1]) - 1) <= TH.A_T3_GROWTH_TOL and abs(p - 1) <= TH.A_T3_EXP_TOL; verdict = 'PASS' if ok else 'FAIL'
        else:
            ok = abs(p - pexp) <= TH.A_T3_ABL_TOL; verdict = 'as predicted: FAILS' if ok else 'NOT as predicted'
        t3[name] = dict(ratio=float(ratio), ratio_over_linear=float(ratio/lin(a[-1])), exponent=float(p), expected=pexp, ok=bool(ok))
        curves['T3 ' + name] = np.stack([a, d])
        say(f"   {name:68s} | growth x{ratio:8.4f} (linear theory x{lin(a[-1]):.4f}; ratio {ratio/lin(a[-1]):.4f}) | exponent {p:+.4f}"
            + (f" (pre-registered {pexp:+.2f})" if pexp is not None else '') + f" | {verdict}")
    out['test3'] = t3

    out['runtime_s'] = time.time() - T_START
    say(f"\nruntime {out['runtime_s']:.0f} s")
    json.dump(out, open(os.path.join(ROOT, 'results', 'itemA_chain.json'), 'w'), indent=1)
    open(os.path.join(ROOT, 'results', 'itemA_chain.txt'), 'w').write('\n'.join(LINES) + '\n')
    np.savez(os.path.join(ROOT, 'results', 'itemA_chain_curves.npz'), names=np.array(list(curves.keys())), **{f'c{i}': v for i, v in enumerate(curves.values())})
    open(os.path.join(ROOT, 'results', 'timing.txt'), 'a').write(f"itemA chain.py {out['runtime_s']:.0f} s\n")


if __name__ == '__main__':
    main()
