"""D: move one column start by one row on the 2D mesh, sudden or ramped over T ticks, one way and as a closed cycle; uniform rest state.
usage: d_move.py  -> results/d_move.txt, d_move.json  (pre-registration: c_thresholds.py block D)"""
import math, time
import numpy as np
import scipy.sparse as sp
import d_ops as DO
import c_thresholds as TH
from c_common import Report

R = Report('d_move')
say = R.say
D = TH.D
WIN = DO.windows(D['M'], D['E_cut'])
_setup = {}


def setup(NY, NB, rule, th, rho, flip=False):
    key = (NY, NB, rule, th, rho, flip)
    if key not in _setup:
        ys, ins = NY//2, NB//2
        mA, mB = DO.build(NY, NB, ys, ins, spare=True), DO.build(NY, NB, ys - 1, ins)
        fA, fB = DO.factors(mA, rule, th, rho, rho), DO.factors(mB, rule, th, rho, rho)
        if flip:        # POST-HOC rule 'flip' (added after the registered rule was seen): in mesh A the unlinked spare slot changes sign at every
            # mesh-dependent factor (it is empty, so A is unchanged).  O_A^+ O_B then has a 90-degree rotation where it had a swap, and its
            # principal power is the real all-pass coupling of M4b; the spare no longer sits at the band edge while uncoupled.
            d = np.ones(2*mB['tot']); d[mA['spare']] = d[mB['tot'] + mA['spare']] = -1.0
            Dg = sp.diags(d).tocsr()
            fA = [(n, (M @ Dg).tocsr() if dep else M, dep) for n, M, dep in fA]
        _setup[key] = dict(mA=mA, mB=mB, UA=DO.product(fA), UB=DO.product(fB), ramp=DO.Ramp(fA, fB))
    return _setup[key]


def rest(mesh):
    tot = mesh['tot']
    psi = np.zeros(2*tot, complex)
    psi[:tot] = 1.0
    if mesh['spare'] is not None:
        psi[mesh['spare']] = 0.0
    return psi/np.linalg.norm(psi)


def run(NY, NB, rule, th, rho, T, cycle=False, flip=False):
    S = setup(NY, NB, rule, th, rho, flip)
    mA, mB, ramp = S['mA'], S['mB'], S['ramp']
    psi = rest(mA)
    cells = mA['tot'] - 1
    sched = [math.sin(math.pi*t/(2*T))**2 for t in range(1, T + 1)]
    if cycle:
        sched = sched + sched[-2::-1] + [0.0]                # up over T ticks, down over T ticks
    for s in sched:
        psi = ramp.tick(psi, s)
    U, mesh = (S['UA'], mA) if cycle else (S['UB'], mB)
    w = DO.read(U, psi, WIN, D['M'])
    ref = rest(mesh)
    out = dict(T=T, cycle=cycle, th=th, rho=rho, cells=cells, nerr=abs(float(np.vdot(psi, psi).real) - 1), wsum=w['one'],
               excited=(1 - abs(np.vdot(ref, psi))**2)*cells, high=w['high']*cells, neg=w['neg']*cells, lowpos=(w['lowpos'] - abs(np.vdot(ref, psi))**2)*cells,
               h=(w['energy'] - 4*th)*cells, kx=DO.kx_share(mesh, psi)*cells, flip=flip)
    if cycle:
        sp_ = mA['spare']
        out['left'] = float(abs(psi[sp_])**2 + abs(psi[mA['tot'] + sp_])**2)*cells
    return out


th, rule, NY, NB = D['th'], D['rule'], D['NY'], D['NB']
say(f"== D0 code checks (mesh {NY} rows x {NB} / {NB + 1} columns, {rule}, th {th}) ==")
rng = np.random.default_rng(3)
worst = {}
for rho in (TH.RHO, 0.0):
    S = setup(NY, NB, rule, th, rho)
    tot = S['mA']['tot']
    v = rng.normal(size=2*tot) + 1j*rng.normal(size=2*tot)
    v /= np.linalg.norm(v)
    e0 = float(np.abs(S['ramp'].tick(v, 0.0) - S['UA'] @ v).max())
    e1 = float(np.abs(S['ramp'].tick(v, 1.0) - S['UB'] @ v).max())
    un = max(abs(np.linalg.norm(S['ramp'].tick(v, s)) - 1) for s in (0.3, 0.7))
    rA, rB = rest(S['mA']), rest(S['mB'])
    st = max(float(np.abs(S['UA'] @ rA - np.exp(-4j*th)*rA).max()), float(np.abs(S['UB'] @ rB - np.exp(-4j*th)*rB).max()))
    w = DO.read(S['UB'], v, WIN, D['M'])
    worst[rho] = max(e0, e1, un, st, abs(w['one'] - 1), S['ramp'].unit)
    say(f"   rho {rho}: U(0) - U_A {e0:.1e}; U(1) - U_B {e1:.1e}; norm at s = 0.3, 0.7 {un:.1e}; rest states stationary {st:.1e}; window sum - 1 {abs(w['one'] - 1):.1e}; "
        f"local blocks unitary / normal to {S['ramp'].unit:.1e}; largest block {S['ramp'].support} slots: " + ', '.join(f'{k} {len(c[0])}' for k, c in S['ramp'].cache.items()))
say(f"   all <= {TH.D_CODE}: {R.check('D0 code checks', max(worst.values()) <= TH.D_CODE, 'mine')}")

res = {}
for rho, lab in ((TH.RHO, 'both gadgets'), (0.0, 'no gadgets (control)')):
    for cyc in (False, True):
        say(f"\n== D{'2 closed cycle (A -> B over T, B -> A over T)' if cyc else '1 one move (A -> B over T ticks)'}, {lab}; all per density (x cells) ==")
        say('   T      excited (1 - rest overlap)   high |E| > 0.55   neg -0.55 < E < 0   in-band (0 < E < 0.55, not rest)   h = <|E|> - 4 th   |k_x| >= pi/4' + ('   left in the cell' if cyc else '') + '   |norm - 1|')
        for T in D['ramps']:
            t0 = time.time()
            r = run(NY, NB, rule, th, rho, T, cyc)
            res[(rho, cyc, T)] = r
            say(f"   {T:<5d}  {r['excited']:.6f}                     {r['high']:.3e}         {r['neg']:.3e}           {r['lowpos']:.3e}                          {r['h']:+.3e}         {r['kx']:.3e}" + (f"       {r['left']:.1e}" if cyc else '') + f"         {r['nerr']:.0e}   ({time.time() - t0:.0f} s)")
g = lambda rho, cyc, T: res[(rho, cyc, T)]
B_, N_ = TH.RHO, 0.0
say('\n== registered comparisons ==')
s = g(B_, False, 1)
cells = s['cells']
say(f"   sudden, both gadgets: total excitation x cells = {s['excited']:.9f} (identity cells / (cells + 1) = {cells/(cells + 1):.9f}): {R.check('D sudden identity', abs(s['excited'] - cells/(cells + 1)) <= TH.D_SUDDEN_TOTAL, 'mine')}")
say(f"   sudden: h = {s['h']:.3f} (in {TH.D_SUDDEN_H}; 1D ungapped M4b {TH.M4B['sudden_h']}): {R.check('D sudden h', TH.D_SUDDEN_H[0] <= s['h'] <= TH.D_SUDDEN_H[1])};   "
    f"high share {s['high']:.3f} (>= {TH.D_SUDDEN_HIGH}): {R.check('D sudden re-excites the gapped doublers', s['high'] >= TH.D_SUDDEN_HIGH, 'mine')}")
h64, h1024 = g(B_, False, 64)['high'], g(B_, False, 1024)['high']
slope = math.log(max(h1024, 1e-300)/h64)/math.log(16)
say(f"   ramp, both gadgets: high share at T = 64: {h64:.2e} (<= {TH.D_RAMP_HIGH_64}): {R.check('D high share at T 64', h64 <= TH.D_RAMP_HIGH_64, 'mine')};   "
    f"log-slope 64 -> 1024: {slope:.2f} (<= {TH.D_RAMP_SLOPE}): {R.check('D high share falls as T^-3.5 or faster', slope <= TH.D_RAMP_SLOPE, 'mine')}")
say(f"   neg share at T = 64: {g(B_, False, 64)['neg']:.2e} (<= {TH.D_NEG_64}): {R.check('D neg share at T 64', g(B_, False, 64)['neg'] <= TH.D_NEG_64, 'mine')}")
kb, kn = g(B_, False, 64)['kx'], g(N_, False, 64)['kx']
say(f"   x-doubler share (|k_x| >= pi/4) at T = 64: both gadgets {kb:.2e}, ungapped {kn:.2e}, ratio {kb/kn:.2e} (<= {TH.D_GAP_HELPS}): {R.check('D the gap protects on a moving mesh', kb <= TH.D_GAP_HELPS*kn, 'mine')}")
hs = [(T, g(B_, False, T)['h']) for T in D['ramps']]
okh = all(h >= -1e-9 for _T, h in hs) and all(h*T <= TH.D_H_T for T, h in hs if T >= 64)
say(f"   h x T for T >= 64: {', '.join(f'{h*T:.3f}' for T, h in hs if T >= 64)} (<= {TH.D_H_T}); smallest h {min(h for _T, h in hs):+.1e}: {R.check('D in-band work ~ 1/T', okh, 'mine')}")
lf = max(g(B_, True, T)['left'] for T in D['ramps'] if T >= 64)
say(f"   cycle: left in the removed cell at T >= 64: {lf:.1e} (<= {TH.D_CYCLE_LEFT}): {R.check('D cycle leaves the cell empty', lf <= TH.D_CYCLE_LEFT, 'mine')}")
rat = [g(B_, True, T)['high']/g(B_, False, T)['high'] for T in (16, 64)]
say(f"   cycle / one move, high share, T = 16, 64: {rat[0]:.2f}, {rat[1]:.2f} (in {TH.D_CYCLE_HIGH}): {R.check('D cycle high share ~ 2 x one move', all(TH.D_CYCLE_HIGH[0] <= x <= TH.D_CYCLE_HIGH[1] for x in rat), 'mine')}")

say('\n== D3 scaling runs (both gadgets, one move) ==')
extra = {}
for lab, args in (('th 0.1, T 64', (NY, NB, rule, 0.1, B_, 64)), ('th 0.025, T 64', (NY, NB, rule, 0.025, B_, 64)), ('th 0.05, T 128', (NY, NB, rule, 0.05, B_, 128)),
                  ('96 x 96, T 64', (96, 96, rule, th, B_, 64)), ('S-cos-16, T 1', (NY, NB, 'S-cos-16', th, B_, 1)), ('S-cos-16, T 64', (NY, NB, 'S-cos-16', th, B_, 64))):
    r = run(*args)
    extra[lab] = r
    say(f"   {lab:<18}: excited {r['excited']:.5f}, high {r['high']:.3e}, neg {r['neg']:.3e}, in-band {r['lowpos']:.3e}, h {r['h']:+.3e}, |k_x| >= pi/4 {r['kx']:.3e}")
b64 = g(B_, False, 64)
f1 = max(extra['th 0.1, T 64']['high'], extra['th 0.025, T 64']['high'])/min(extra['th 0.1, T 64']['high'], extra['th 0.025, T 64']['high'])
say(f"   high share between th = 0.1 and 0.025 at T = 64: factor {f1:.2f} (< {TH.D_THETA_HIGH}): {R.check('D high share does not scale with th', f1 < TH.D_THETA_HIGH, 'mine')}")
a, b = extra['th 0.1, T 64']['neg'], extra['th 0.05, T 128']['neg']
f2 = max(a, b)/min(a, b)
say(f"   neg share at (th 0.1, T 64) {a:.2e} against (th 0.05, T 128) {b:.2e}: factor {f2:.2f} (< {TH.D_THETA_NEG}): {R.check('D neg share depends on th x T', f2 < TH.D_THETA_NEG, 'mine')}")
e = extra['96 x 96, T 64']
dv = max(abs(e['high']/b64['high'] - 1), abs(e['neg']/b64['neg'] - 1))
say(f"   96 x 96 against 64 x 64 at T = 64: high {e['high']:.3e} / {b64['high']:.3e}, neg {e['neg']:.3e} / {b64['neg']:.3e}: largest difference {dv:.1%} (<= {TH.D_SIZE:.0%}): {R.check('D mesh size', dv <= TH.D_SIZE, 'mine')}")

say("\n== POST-HOC: second ramp rule 'flip' (the unlinked spare slot of mesh A changes sign at every mesh-dependent factor; O_A^+ O_B then has a 90-degree")
say("   rotation where it had a swap and its principal power is the real all-pass coupling of M4b).  One move and closed cycle, per density ==")
flipres = {}
for rho, lab in ((TH.RHO, 'both gadgets'), (0.0, 'no gadgets')):
    S = setup(NY, NB, rule, th, rho, True)
    say(f"   {lab}: eigenvalues -1 left in the local blocks: " + ', '.join(f"{k} {int((np.abs(np.abs(c[2]) - np.pi) < 1e-6).sum())} of {len(c[0])}" for k, c in S['ramp'].cache.items()))
    say('      T      move: high        neg         in-band     h            |k_x| >= pi/4   | cycle: excited   high        neg         h            left in the cell')
    for T in D['ramps']:
        r, c = run(NY, NB, rule, th, rho, T, False, True), run(NY, NB, rule, th, rho, T, True, True)
        flipres[f'{rho}_{T}'] = dict(move=r, cycle=c)
        say(f"      {T:<5d}        {r['high']:.2e}    {r['neg']:.2e}    {r['lowpos']:.2e}    {r['h']:+.2e}    {r['kx']:.2e}        |        {c['excited']:.2e}   {c['high']:.2e}    {c['neg']:.2e}    {c['h']:+.2e}    {c['left']:.1e}")
R.data['flip'] = flipres
f0 = [flipres[f'0.0_{T}']['move'] for T in (64, 256, 1024)]
say(f"   no gadgets, 'flip': the high-energy share falls as T^{math.log(f0[2]['high']/f0[0]['high'])/math.log(16):.1f} (64 -> 1024), but the share at |k_x| >= pi/4 (the ungapped doubler valleys) GROWS with T:")
say(f"   {f0[0]['kx']:.1f}, {f0[1]['kx']:.1f}, {f0[2]['kx']:.1f} per density.  With both gadgets the high-energy share grows instead ({', '.join(f'{flipres[f"{TH.RHO}_{T}"]["move"]["high"]:.1f}' for T in (64, 256, 1024))}).")
say("   Diagnosis: with either rule the half-made mesh (0 < s < 1) does not hold the rest state (the blocks keep an eigenvalue -1 whose fractional power is a complex")
say("   link phase, a partial flux tube), so the whole rest state scatters for as long as the ramp lasts.  Neither rule is an adiabatic insertion; the registered")
say("   expectations failed because of the ramp rule, and the question 'does a slow move re-excite the gapped doublers' is NOT answered by these runs.")
say("   What is established: (1) a sudden move excites one cell's worth of probability, 99.5 % of it above the doubler gap, h = 1.35 (rule-independent);")
say("   (2) a unitary, local interpolation exists but an interpolation is not enough: every intermediate mesh needs its own exact rest state (a fractional-cell")
say("   splice AND fractional gadget bonds), which has not been constructed.")

say('\n== D4 against the ungapped 1D insertion (sim_tenflow M4b, m = 0.1, stored) and the Earth-heating arithmetic ==')
say(f"   sudden: h {s['h']:.3f} (M4b {TH.M4B['sudden_h']}); neg {s['neg']:.3f} (M4b {TH.M4B['sudden_neg']}); high-energy share {s['high']:.3f} (M4b: no gap, not defined)")
for T in (64, 256, 1024):
    r = g(B_, False, T)
    say(f"   T {T:<5d}: neg {r['neg']:.1e} (M4b {TH.M4B['neg'][T]:.1e});  high {r['high']:.1e};  h {r['h']:+.2e} (M4b {TH.M4B['h'][T]:+.2e}, a moving-packet effect of either sign)")
irr = [(T, g(B_, False, T)['high'] + g(B_, False, T)['neg']) for T in (64, 256, 1024)]
p = math.log(irr[-1][1]/irr[0][1])/math.log(16)
say(f"   irreversible share (high + neg) ~ T^{p:.2f} between 64 and 1024;  energy per unit of it: of order the gap (0.6 per tick) for 'high', 8 th for 'neg'.")
hT = hs[-1][1]*hs[-1][0]
say(f"   Earth (arithmetic): the bound is h < {TH.EARTH_H_MAX:g} per insertion; measured h = {s['h']:.2f} (sudden) and {hs[-1][1]:.2f} at T = 1024 with the registered rule: excluded by ~{hs[-1][1]/TH.EARTH_H_MAX:.0e}")
say(f"   for every ramp tried.  No T-law could be extracted (h falls only as T^{math.log(hs[-1][1]/hs[3][1])/math.log(16):.2f}); ticks available per insertion ~{TH.EARTH_TICKS_PER_INSERTION:g} (m4.txt).")
say("   Not covered: an adiabatic ramp rule (see POST-HOC above), nucleon-scale coin angles, a packet in motion, more than one start, 3D.")
R.data['runs'] = {f'{k[0]}_{"cycle" if k[1] else "move"}_{k[2]}': v for k, v in res.items()}
R.data['extra'] = extra
R.close()
