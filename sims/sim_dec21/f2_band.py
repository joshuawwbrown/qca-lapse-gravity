"""F2: the twisted gadget in the band (1D two-component sigma_y version; 3D palindromic four-component k-space), and what light's
alpha k^2 does at cosmic-ray momenta.  -> results/f2_band.txt, .json.   Pre-registration: prereg_f2.py."""
import math, os, sys
import numpy as np
import mpmath as mp
import bandlib as B
import prereg_f2 as PR
from common import Report, HBAR, C_LIGHT, T_PLANCK, E_PLANCK_EV, MP_EV, CELL_BOUND_M, theta_nucleon, tick_of_cell

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vendor'))
import e_tick3d as E3                                        # copy of the tick definitions of sim_dec20_E/e_census.py (via the critique's copy)

R = Report('f2_band')
say = R.say
RHO = PR.RHO
TK = {'twisted': B.Tick('c1', 'twisted', RHO), 'wilson': B.Tick('c1', 'wilson', RHO), 'none': B.Tick('c1', 'wilson', 0.0)}


def vel(tk, k, th, h=1e-5):
    e = B.E1(tk, np.array([k - 2*h, k - h, k + h, k + 2*h]), th)
    return float((8*(e[2] - e[1]) - (e[3] - e[0]))/(12*h))


# ------------------------------------------------------------------------------------------------ (a) limiting speed
say("== (a) limiting speed.  k = 0: c_eff^2 = E0 E''(0) against c^2 = 4 ==")
THS = (0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125, 1e-3)
ce = {}
for name, tk in TK.items():
    ce[name] = [B.one_walker(tk, th)['c2']/4 - 1 for th in THS]
    say(f"   {name:8s}: c_eff^2/c^2 - 1 = " + ', '.join(f"{x:+.3e}" for x in ce[name]) + f"   (th = {', '.join(f'{t:g}' for t in THS)})")
same = max(abs(a - b) for a, b in zip(ce['twisted'], ce['none']))
sec = max(abs(math.sqrt(1 + x) - 1)/th**2 for x, th in zip(ce['twisted'], THS))
wil = [(math.sqrt(1 + x) - 1)/th for x, th in zip(ce['wilson'], THS)]
say(f"   twisted minus no gadget: largest difference {same:.1e} (<= {PR.M1_SAME}): {R.check('M1 twisted cone speed = ungapped cone speed', same <= PR.M1_SAME, 'mine')}")
say(f"   twisted: |c_eff/c - 1| / th^2 at most {sec:.3f} (<= {PR.M1_SECOND}): {R.check('P1 no first-order speed shift at k = 0 (1D twisted)', sec <= PR.M1_SECOND)}")
say(f"   wilson: (c_eff/c - 1)/th = {', '.join(f'{x:.4f}' for x in wil)} (0.282 +- 0.005 at th <= 0.0125): "
    f"{R.check('M1 wilson first-order shift 0.282 th', all(abs(x - PR.M1_WILSON[0]) <= PR.M1_WILSON[1] for x, th in zip(wil, THS) if th <= 0.0125), 'mine')}")
R.data['ceff'] = dict(th=THS, **ce)

say("\n   k >> th: group speed against light of the same |k|:  dev(k) = v(k)/v_light(|k|) - sqrt(1 - (E0/E)^2);  even = (dev(k) + dev(-k))/2, odd = (dev(k) - dev(-k))/2")
hi = {}
for name in ('twisted', 'wilson'):
    tk = TK[name]
    rows = []
    for th in (0.003125, 0.0125):
        for k in (0.03, 0.1, 0.3):
            vl = vel(tk, k, 0.0)
            d = []
            for s in (1, -1):
                E = float(B.E1(tk, s*k, th)[0])
                d.append(s*vel(tk, s*k, th)/vl - math.sqrt(1 - (4*th/E)**2))
            oddE = float(B.E1(tk, k, th)[0] - B.E1(tk, -k, th)[0])
            rows.append(dict(th=th, k=k, even=(d[0] + d[1])/2, odd=(d[0] - d[1])/2, oddE=oddE, v_light=vl))
            say(f"   {name:8s} th {th:<9g} k {k:<5g}: even/th {rows[-1]['even']/th:+.4f}   odd/(th k) {rows[-1]['odd']/(th*k):+.4f}   [E(k) - E(-k)]/(th k|k|) {oddE/(th*k*k):+.4f}   light v/2 - 1 = {vl/2 - 1:+.3e}")
    hi[name] = rows
R.data['high_k'] = hi
tw = [r for r in hi['twisted'] if r['k'] <= 0.1]
co = [r['oddE']/(r['th']*r['k']**2) for r in tw]
say(f"   twisted: [E(k) - E(-k)]/(th k|k|) for k = 0.03, 0.1: {', '.join(f'{x:.3f}' for x in co)} (registered {PR.P2_COEF}): {R.check('P2 odd term -0.66 th k|k|', all(PR.P2_COEF[0] <= x <= PR.P2_COEF[1] for x in co))}")
ev = max(abs(r['even'])/r['th'] for r in tw)
od = [-r['odd']/(r['th']*r['k']) for r in tw]
say(f"   twisted: even part / th at most {ev:.4f} (<= {PR.M2_EVEN}): {R.check('M2 no k-independent first-order speed term at k >> th', ev <= PR.M2_EVEN, 'mine')};   "
    f"odd part = -a th |k|, a = {', '.join(f'{x:.3f}' for x in od)} (registered {PR.M2_ODD}): {R.check('M2 direction-dependent speed -+0.33 th |k|', all(PR.M2_ODD[0] <= x <= PR.M2_ODD[1] for x in od), 'mine')}")
say(f"   wilson for comparison: even part / th = {', '.join(f'{r['even']/r['th']:+.3f}' for r in hi['wilson'])} (the known +0.28 th shift persists at k >> th), odd part 0.")

al = {name: [(vel(TK[name], k, 0.0)/2 - 1)/k**2 for k in (0.02, 0.05)] for name in ('twisted', 'wilson', 'none')}
say(f"   light (th = 0): (v/2 - 1)/k^2 at k = 0.02, 0.05: twisted {al['twisted'][0]:.4f}, {al['twisted'][1]:.4f};  wilson {al['wilson'][0]:.4f}, {al['wilson'][1]:.4f};  no gadget {al['none'][0]:.1e}, {al['none'][1]:.1e}")
say(f"   alpha = {PR.P4_ALPHA} +- {PR.P4_TOL} with either gadget: {R.check('P4 light alpha 0.149', all(abs(al[n][0] - PR.P4_ALPHA) <= PR.P4_TOL for n in ('twisted', 'wilson')))}")
ALPHA = al['twisted'][0]
R.data['alpha'] = al

# ------------------------------------------------------------------------------------------------ (b) free fall
say("\n== (b) free-fall factor at rest, F = (dlnE0/dln th) c_eff^2/c^2 ==")
ff = {}
for name, tk in TK.items():
    ff[name] = []
    for th in THS:
        ow = B.one_walker(tk, th)
        ff[name].append(ow['w1']*ow['c2']/4 - 1)
    say(f"   {name:8s}: F - 1 = " + ', '.join(f"{x:+.3e}" for x in ff[name]))
sec = max(abs(x)/th**2 for x, th in zip(ff['twisted'], THS))
wl = [x/th for x, th in zip(ff['wilson'], THS)]
say(f"   twisted: |F - 1|/th^2 at most {sec:.3f} (<= {PR.M3_SECOND}): {R.check('M3 no first-order free-fall shift (1D twisted)', sec <= PR.M3_SECOND, 'mine')};   "
    f"wilson (F - 1)/th at th <= 0.0125: {', '.join(f'{x:.4f}' for x, th in zip(wl, THS) if th <= 0.0125)} (0.5646 to 2 %): "
    f"{R.check('M3 wilson free-fall shift 0.5646 th', all(abs(x/PR.M3_WILSON[0] - 1) <= PR.M3_WILSON[1] for x, th in zip(wl, THS) if th <= 0.0125), 'mine')}")
say("   moving packets: g(k) = (dE/dth)(k) E(k) / (16 th)  (1 for E^2 = E_light^2 + 16 th^2);  even and odd parts in +-k")
mv = []
for th in (0.003125, 0.0125):
    for k in (0.03, 0.1):
        g = []
        for s in (1, -1):
            d = 1e-4
            e = [float(B.E1(TK['twisted'], s*k, th*(1 + x*d))[0]) for x in (-1, 0, 1)]
            g.append((e[2] - e[0])/(2*d*th)*e[1]/(16*th))
        mv.append(dict(th=th, k=k, even=(g[0] + g[1])/2 - 1, odd=(g[0] - g[1])/2))
        say(f"   twisted th {th:<9g} k {k:<5g}: even - 1 = {mv[-1]['even']:+.3e},  odd = {mv[-1]['odd']:+.3e} = {mv[-1]['odd']/k:+.3f} |k|")
say(f"   odd part / |k| within [-1, 1]: {R.check('M3 direction dependence of the pull at k >> th', all(abs(r['odd']/r['k']) <= 1.0 for r in mv), 'mine')}")
say("   reading: a packet moving along +x and one along -x are pulled differently by a relative amount of order |k| at equal energy in the 1D sigma_y version")
say("   (the odd term is 'th k|k|', so its th-derivative is of the same relative order as the mass term's); this is a property of the 1D stand-in.")
R.data['freefall'] = dict(th=THS, moving=mv, **ff)

# ------------------------------------------------------------------------------------------------ (c) doubler gaps
say("\n== (c) doubler gaps: local minima of E(k) other than k = 0, and the smallest E outside |k| < pi/4 ==")
gp = {}
k = B.grid(8192)
for name in ('twisted', 'wilson'):
    for rho in (0.1, 0.2, 0.3, 0.4):
        tk = B.Tick('c1', name, rho)
        for th in (0.0, 0.0125, 0.05):
            E = B.E1(tk, k, th)
            mins = [(float(k[i]), float(E[i])) for i in range(len(k)) if E[i] < E[i - 1] and E[i] < E[(i + 1) % len(k)] and abs(k[i]) > 0.05]
            gp[f'{name}_{rho}_{th}'] = dict(out=float(E[np.abs(k) >= math.pi/4].min()), minima=mins, top=float(E.max()))
        say(f"   {name:8s} rho {rho}: smallest E outside the box at th = 0, 0.0125, 0.05: " + ', '.join(f"{gp[f'{name}_{rho}_{th}']['out']:.4f}" for th in (0.0, 0.0125, 0.05))
            + ";  other local minima at th = 0.0125 (k/pi: E): " + (', '.join(f"{a/math.pi:+.2f}: {b:.3f}" for a, b in gp[f'{name}_{rho}_0.0125']['minima']) or 'none')
            + f";  band top {gp[f'{name}_{rho}_0.0125']['top']:.3f}")
gt, gw = [gp[f'twisted_{RHO}_{th}']['out'] for th in (0.0, 0.0125, 0.05)], [gp[f'wilson_{RHO}_{th}']['out'] for th in (0.0, 0.0125, 0.05)]
lm = min([b for th in (0.0, 0.0125, 0.05) for _a, b in gp[f'twisted_{RHO}_{th}']['minima']] + gt)
say(f"   rho 0.3: twisted against wilson differ by at most {max(abs(a/b - 1) for a, b in zip(gt, gw)):.2%} (<= 2 %) and the lowest doubler energy is {lm:.3f} (>= {PR.M4_GAP}): "
    f"{R.check('M4 twisted gaps the doublers like wilson', max(abs(a/b - 1) for a, b in zip(gt, gw)) <= PR.M4_SAME and lm >= PR.M4_GAP, 'mine')}")
R.data['gaps'] = gp

# ------------------------------------------------------------------------------------------------ 3D k-space (no dynamics)
say("\n== 3D four-component palindromic tick + twisted gadget (k-space only; vendor/e_tick3d.py) ==")


def br3(kv, th, kind):
    p = E3.phases(np.array(kv, float), th, kind, 0.0 if kind == 'pal' else RHO)
    return float(p[2]), float(p[3])


d3 = {}
for nm, n in (('100', (1, 0, 0)), ('110', (1, 1, 0)), ('111', (1, 1, 1))):
    n = np.array(n, float)/np.linalg.norm(n)
    rows = []
    for th in (0.003125, 0.0125):
        for kk in (0.03, 0.1):
            e, em = br3(kk*n, th, 'pal+twisted'), br3(-kk*n, th, 'pal+twisted')
            rows.append(dict(th=th, k=kk, split=(e[1] - e[0])/(th*kk*kk), odd_lo=e[0] - em[0], odd_hi=e[1] - em[1]))
    h = 1e-4
    v0 = [(br3((kk + h)*n, 0.0, 'pal+twisted')[1] - br3((kk - h)*n, 0.0, 'pal+twisted')[1])/(2*h) for kk in (0.02, 0.05)]
    sp0 = max(br3(kk*n, 0.0, 'pal+twisted')[1] - br3(kk*n, 0.0, 'pal+twisted')[0] for kk in (0.03, 0.1, 0.3))
    d3[nm] = dict(rows=rows, alpha=[(v/2 - 1)/kk**2 for v, kk in zip(v0, (0.02, 0.05))], light_split=sp0)
    say(f"   ({nm}): spin-branch split / (th k^2) = {', '.join(f'{r['split']:.4f}' for r in rows)} (th 0.003125, 0.0125 x k 0.03, 0.1);  E(k) - E(-k) per branch at most "
        f"{max(max(abs(r['odd_lo']), abs(r['odd_hi'])) for r in rows):.1e};  light alpha {d3[nm]['alpha'][0]:+.4f}, {d3[nm]['alpha'][1]:+.4f};  light's own branch split at most {sp0:.1e}")
ok3 = all(abs(r['split']/PR.P3_SPLIT[nm] - 1) <= PR.P3_TOL for nm in d3 for r in d3[nm]['rows'])
say(f"   splits 0.15 / 0.075 / 0.049 th k^2 within 10 %: {R.check('P3 3D spin-branch splitting', ok3)}")
say("   reading: in 3D the twisted term does not make E(k) odd; it splits the two spin states of a massive walker by s th k^2 (helicity-like), light stays unsplit.")
R.data['d3'] = d3
say("   ADDED after the first run (results/f2_band_firstrun.txt), because light's alpha came out NEGATIVE on (110) and (111): alpha over all directions, th = 0")
gold = (1 + 5**0.5)/2
ii = np.arange(4000) + 0.5
zz = 1 - 2*ii/4000
nn = np.stack([np.sqrt(1 - zz*zz)*np.cos(2*math.pi*ii/gold), np.sqrt(1 - zz*zz)*np.sin(2*math.pi*ii/gold), zz], 1)
amap = {}
for kind in ('pal', 'pal+twisted', 'pal+wilson'):
    def vtop(nv, kk, h=1e-4):
        a = E3.phases((kk + h)*nv, 0.0, kind, 0.0 if kind == 'pal' else RHO)[..., 3]
        b = E3.phases((kk - h)*nv, 0.0, kind, 0.0 if kind == 'pal' else RHO)[..., 3]
        return (a - b)/(2*h)
    al3 = (vtop(nn, 0.02)/2 - 1)/0.02**2
    ax3 = {nm: float((vtop(np.array([n_], float)/np.linalg.norm(n_), 0.02)[0]/2 - 1)/0.02**2) for nm, n_ in (('100', (1, 0, 0)), ('110', (1, 1, 0)), ('111', (1, 1, 1)))}
    amap[kind] = dict(axis=ax3, max=float(al3.max()), min=float(al3.min()), frac_pos=float((al3 > 0).mean()), mean=float(al3.mean()))
    say(f"   {kind:12s}: alpha(100) {ax3['100']:+.4f}, (110) {ax3['110']:+.4f}, (111) {ax3['111']:+.4f};  over 4000 directions: max {al3.max():+.4f}, min {al3.min():+.4f}, mean {al3.mean():+.4f}, "
        f"share of the sky with alpha > 0: {(al3 > 0).mean():.3f}")
say("   reading: the palindromic tick alone already makes light slower than c off axis (alpha -0.50 on (110), -0.67 on (111)); the gadget adds +0.149 on the axes.")
say("   A charged walker can outrun soft light only where alpha > 0 (cones around the six axes); elsewhere high-energy light is SLOWER, which time-of-flight bounds (LHAASO) see.")
R.data['alpha_map'] = amap

# ------------------------------------------------------------------------------------------------ cosmic rays
say("\n== cosmic-ray momenta (arithmetic on the measured band; constants typed from memory in common.py) ==")
say(f"   t_Planck {T_PLANCK:.4e} s, E_Planck {E_PLANCK_EV:.4e} eV, proton {MP_EV:.5e} eV.  Units: k = E tick / (2 hbar), th_N = m c^2 tick / (4 hbar).")
say("   Observed (checked on the web during this run): Telescope Array 'Amaterasu' 2.44e20 eV (arXiv:2311.14231); Fly's Eye 1991 (3.2 +- 0.9)e20 eV.")
say("   Composition of these events is not known; a proton is the most constraining case and iron (A = 56) the least.")
mp.mp.dps = 60


def mp_tick(k, th, kind):
    c, s = mp.cos(th), mp.sin(th)
    C = mp.matrix([[c, -1j*s], [-1j*s, c]])
    Sx = mp.matrix([[mp.e**(-1j*k), 0], [0, mp.e**(1j*k)]])
    mvm = lambda d: mp.matrix([[mp.e**(-1j*k*d), 0], [0, 1]])

    def rr(a):
        c2, s2 = mp.cos(a), mp.sin(a)
        return mp.matrix([[c2, -1j*s2], [-1j*s2, c2]]) if kind == 'wilson' else mp.matrix([[c2, -s2], [s2, c2]])
    G = mp.eye(2)
    for d1, d2 in ((1, -1), (-1, 1)):
        G = mvm(d2)*rr(-RHO)*mvm(d1)*rr(RHO)*G
    return C*C*Sx*C*Sx*C*G


def mp_E(k, th, kind):
    U = mp_tick(mp.mpf(k), mp.mpf(th), kind)
    u0 = mp.re(U[0, 0] + U[1, 1])/2
    M = (U - u0*mp.eye(2))
    s = mp.sqrt(abs(M[0, 0]*M[1, 1] - M[0, 1]*M[1, 0]))
    return mp.atan2(s, u0)


def mp_v(k, th, kind):
    h = mp.mpf(k)*mp.mpf('1e-12')
    return (mp_E(k + h, th, kind) - mp_E(k - h, th, kind))/(2*h)


chk = abs(float(mp_E(0.1, 0.0125, 'twisted')) - float(B.E1(TK['twisted'], 0.1, 0.0125)[0])) + abs(float(mp_E(-0.3, 0.05, 'wilson')) - float(B.E1(TK['wilson'], -0.3, 0.05)[0]))
say(f"   code check, 60-digit tick against bandlib at two points: {chk:.1e}")
cos = {}
for label, tick in (('Planck tick', 1.0), (f'cell {CELL_BOUND_M:g} m', tick_of_cell(CELL_BOUND_M))):
    thN = theta_nucleon(tick)
    EP = E_PLANCK_EV/tick                                    # hbar / tick in eV
    k20 = PR.E_COSMIC_EV/(2*EP)
    formula = (2/ALPHA)**0.25*math.sqrt(MP_EV*EP)
    out = dict(tick=tick, thN=thN, k20=k20, formula=formula)
    for kind in ('twisted', 'wilson'):
        kth = mp.findroot(lambda kk: mp_v(kk, thN, kind) - 2, mp.mpf(formula/(2*EP)))
        out[f'Eth_{kind}'] = float(mp_E(kth, thN, kind))*EP
        out[f'dv20_{kind}'] = float(mp_v(k20, thN, kind)/2 - 1)
        out[f'odd20_{kind}'] = float((mp_v(k20, thN, kind) + mp_v(-k20, thN, kind))/2) if kind == 'twisted' else 0.0
    out['light20'] = float(mp_v(k20, 0, 'twisted')/2 - 1)
    cos[label] = out
    say(f"   {label}: th_N = {thN:.3e};  a {PR.E_COSMIC_EV:.0e} eV proton has k = {k20:.3e} per cell.")
    say(f"      speed over soft light at that k (direct 60-digit band): twisted {out['dv20_twisted']:+.3e}, wilson {out['dv20_wilson']:+.3e};  light of the same k: {out['light20']:+.3e}")
    say(f"      twisted, v(+k) against v(-k): half-difference / c = {out['odd20_twisted']/2:+.2e}  (the odd term; 0.33 th_N k = {0.33*thN*k20:.2e})")
    say(f"      proton group speed reaches soft light's at E = {out['Eth_twisted']:.3e} eV (twisted, direct), {out['Eth_wilson']:.3e} eV (wilson, direct);  "
        f"formula (2/alpha)^(1/4) sqrt(m c^2 hbar/tick) = {formula:.3e} eV")
P = cos['Planck tick']
lo, hi_ = PR.M5_ETH
say(f"   Planck tick: threshold {P['Eth_twisted']:.2e} eV in [{lo:.1e}, {hi_:.1e}]: {R.check('M5 threshold 6.5e18 eV at a Planck tick', lo <= P['Eth_twisted'] <= hi_, 'mine')};   "
    f"direct against formula {P['Eth_twisted']/P['formula'] - 1:+.2%} (<= 2 %): {R.check('M5 direct evaluation = formula', abs(P['Eth_twisted']/P['formula'] - 1) <= PR.M5_DIRECT, 'mine')}")
lo, hi_ = PR.P5_RANGE_EV
say(f"   the plan's 7-9e18 eV: {R.check('P5 critique arithmetic 7-9e18 eV', lo <= P['Eth_twisted'] <= hi_)}  (its script multiplies (2/alpha)^(1/4) by sqrt(m 2 E_Planck); with k = E tick/2 hbar the factor is sqrt(m E_Planck))")
odd3 = max(PR.P3_SPLIT.values())*P['thN']*P['k20']
say(f"   twisted gadget's own terms at 1e20 eV, Planck tick: 1D odd term |dv/c| = {abs(P['odd20_twisted'])/2:.1e};  3D spin split dv/c = s th k = {odd3:.1e}   (< {PR.M5_DV}): "
    f"{R.check('M5 twisted-specific terms are negligible at cosmic-ray momenta', abs(P['odd20_twisted'])/2 < PR.M5_DV and odd3 < PR.M5_DV, 'mine')}")
say("   What fails is common to both gadgets: light's alpha k^2.  Above the threshold a charged walker would be faster than soft light and radiate")
say("   (vacuum Cherenkov); cosmic rays of energy E_obs exist, so the threshold must lie above E_obs:  tick <= t_Planck (E_th(Planck tick) / E_obs)^2 x (m / m_p).")
bounds = {}
for lab, Eobs in (('1e20 eV (plan)', 1e20), ('2.44e20 eV (Amaterasu)', 2.44e20), ('3.2e20 eV (Fly\'s Eye)', 3.2e20)):
    tb = (P['Eth_twisted']/Eobs)**2
    bounds[lab] = dict(E=Eobs, tick_proton=tb, tick_iron=56*tb, cell_proton_m=tb*C_LIGHT*T_PLANCK/2, alpha_planck=ALPHA*tb**2)
    say(f"      E_obs = {lab}: proton: tick <= {tb:.2e} t_Planck (cell <= {bounds[lab]['cell_proton_m']:.1e} m);  iron: tick <= {56*tb:.2e} t_Planck;  "
        f"or, at a Planck tick, alpha <= {bounds[lab]['alpha_planck']:.1e} (proton), {56**2*bounds[lab]['alpha_planck']:.1e} (iron)")
b0 = bounds['1e20 eV (plan)']
lo, hi_ = PR.M5_TICK
say(f"   1e20 eV protons: tick <= {b0['tick_proton']:.2e} t_Planck in [{lo}, {hi_}]: {R.check('M5 tick bound 4.2e-3 t_Planck', lo <= b0['tick_proton'] <= hi_, 'mine')};   "
    f"alpha <= {b0['alpha_planck']:.2e} in {PR.M5_ALPHA}: {R.check('M5 alpha bound 2.7e-6 at a Planck tick', PR.M5_ALPHA[0] <= b0['alpha_planck'] <= PR.M5_ALPHA[1], 'mine')}")
say(f"   For scale: the LHAASO cell bound is {CELL_BOUND_M:g} m = a tick of {tick_of_cell(CELL_BOUND_M):.2e} t_Planck; there the threshold is {cos[f'cell {CELL_BOUND_M:g} m']['Eth_twisted']:.2e} eV.")
say("   Finding 13's 128-bit window needs a tick >= 2^21.5 t_Planck; this bound asks for a tick below t_Planck.  Both cannot hold with alpha = 0.149.")
fpos = R.data['alpha_map']['pal+twisted']['frac_pos']
say(f"   In 3D (palindromic + twisted) alpha > 0 on {fpos:.1%} of directions (largest {R.data['alpha_map']['pal+twisted']['max']:+.3f}, on the axes), so the bound above applies to cosmic rays arriving within")
say(f"   those cones; it is evaded only if every observed event above the threshold came from the other {1 - fpos:.1%} of the lattice's sky.  The largest |alpha| is {abs(R.data['alpha_map']['pal+twisted']['min']):.2f}")
say(f"   (subluminal, on (111)): a time-of-flight bound derived with 0.149 tightens by sqrt({abs(R.data['alpha_map']['pal+twisted']['min']):.2f}/0.149) = {math.sqrt(abs(R.data['alpha_map']['pal+twisted']['min'])/0.149):.1f} in cell size.")
say("   Caveats: the toy has no charge or photon emission; this is the kinematic condition only, with the standard coupling assumed.  The 1e-23 Coleman-Glashow")
say("   scale in OBSERVATIONS.md is recalled, not checked.  alpha is the on-axis value; 3D values per direction are in the table above.")
R.data['cosmic'], R.data['bounds'] = cos, bounds

# ------------------------------------------------------------------------------------------------ kinematic check of the threshold
say("\n== kinematic check in the band (no expansion): smallest k with E(k) - E(k - q) = E_light(q) for some q > 0, against the k where v = 2 ==")
kin = []
for name in ('twisted', 'wilson'):
    tk = TK[name]
    for th in (1e-3, 1e-2):
        def emit(kk):
            q = kk*np.linspace(0.002, 1.0, 500)
            f = float(B.E1(tk, kk, th)[0]) - B.E1(tk, kk - q, th) - B.E1(tk, q, 0.0)
            return float((f/q).max())
        ks = np.linspace(0.3, 3.0, 136)*math.sqrt(th)
        fe = [emit(x) for x in ks]
        fv = [vel(tk, x, th) - 2 for x in ks]
        cross = lambda f: next((float(ks[i] - f[i]*(ks[i + 1] - ks[i])/(f[i + 1] - f[i])) for i in range(len(ks) - 1) if f[i] <= 0 < f[i + 1]), None)
        ke, kv = cross(fe), cross(fv)
        kin.append(dict(kind=name, th=th, k_emit=ke, k_v=kv, formula=(2/ALPHA)**0.25*math.sqrt(th)))
        say(f"   {name:8s} th {th:g}: emission opens at k = {ke:.5f};  v = 2 at k = {kv:.5f};  (2/alpha)^(1/4) sqrt(th) = {kin[-1]['formula']:.5f}")
say(f"   emission threshold = speed threshold within 2 %: {R.check('M6 Cherenkov kinematics = group speed over soft light', all(r['k_emit'] and abs(r['k_emit']/r['k_v'] - 1) <= PR.M6_TOL for r in kin), 'mine')}")
say("   (wilson's threshold is lower than the formula because its +0.28 th speed shift adds to alpha k^2.)")
R.data['kinematic'] = kin
R.close()
