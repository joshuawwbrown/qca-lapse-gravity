"""Plan G report: results/g1.txt, g1.json from results/runs (registered), results/posthoc (post-hoc grid), results/validate.json."""
import glob, json, math, os
import numpy as np
import g_prereg as P
import g_runs

HERE = os.path.dirname(os.path.abspath(__file__))
out, checks, summ = [], [], {}


def say(s=''):
    print(s, flush=True)
    out.append(s)


def chk(name, ok):
    checks.append((name, bool(ok)))
    return 'as registered' if ok else 'NOT as registered'


def T_of(u):
    return (math.sqrt(1 + u*u) - 1)/u


def slope(x, y, n=4):
    x, y = np.log(np.array(x[-n:], float)), np.log(np.array(y[-n:], float))
    return float(np.polyfit(x, y, 1)[0])


rd = lambda fn: open(os.path.join(HERE, 'results', fn)).read().strip()
R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(HERE, 'results', 'runs', '*.json'))}
PH = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, 'results', 'posthoc', '*.json'))]
J = g_runs.jobs()
missing = [j['name'] for j in J if j['name'] not in R]
allr = list(R.values())
say(f"== G1 seam scattering of MASSIVE packets, frequency domain: {len(R)} runs of {len(J)} registered; missing: {', '.join(missing) or 'none'}; post-hoc grid: {len(PH)} runs ==")
say(f"   pre-registration written {rd('prereg_written.txt')}, runs started {rd('runs_started.txt')}; notes: results/run_notes.txt")
say(f"   largest |flux balance| {max(abs(r['balance']) for r in allr + PH):.1e}; largest solver residual {max(r['resid'] for r in allr + PH):.1e}; most iterations {max(r['iters'] for r in allr + PH)}; "
    f"solver time {sum(r['seconds'] for r in allr + PH)/60:.1f} core-minutes (finished runs only)")
V = {}
vf = os.path.join(HERE, 'results', 'validate.json')
if os.path.exists(vf):
    V = json.load(open(vf))
    say(f"   validation (results/validate.txt): th = 0 against sim_floor f1.json over {V['r0_rows']} rows: largest relative difference {V['r0']:.1e}; iterative against dense {V['r1']:.1e}; "
        f"time domain against frequency domain (th = 0.2) {V['r2']:.2%}; rest state after 50 ticks {V['r3']:.1e}")
else:
    say('   validation: NOT FINISHED')

# massless sigma_H(q) from sim_floor (for the ratio h)
F1 = json.load(open(os.path.join(HERE, '..', 'sim_floor', 'results', 'f1.json')))['A']


def massless_H(rule, q):
    rows = sorted(F1[rule], key=lambda r: r['q'])
    return float(np.exp(np.interp(math.log(q), [math.log(r['q']) for r in rows], [math.log(r['sigma_H']) for r in rows])))


def scan(run, rule):
    rows = [r for r in allr if r['job']['run'] == run and r['rule'] == rule]
    return sorted(rows, key=lambda r: (-r['job']['u'], -r['th']))


def table(rows, rule):
    say('      th          u           v/c         q           N        sigma_G/q  G_tr/q   sigma_Y     sigma_H     sigma_X     X/F_X      H/(T H0)   R0(2N+1)^2')
    for r in rows:
        u = r['job']['u']
        say(f"      {r['th']:.4e}  {u:.4e}  {r['v']:.4e}  {r['q']:.4e}  {r['N']:8d}  {r['sigma_G']/r['q']:.5f}    {r['sigma_G_tr']/r['q']:.4f}   {r['sigma_Y']:.3e}   {r['sigma_H']:.3e}   {r['sigma_X']:.3e}   "
            f"{r['sigma_X']/P.FX[rule]:.3e}  {r['sigma_H']/(T_of(u)*massless_H(rule, r['w']/2)):.3f}      {r['R0']*(2*r['N'] + 1)**2:.4f}")


say('\n   columns: X/F_X = sigma_X / massless floor (2.102e-8, 7.881e-9);  H/(T H0) = sigma_H / (T x massless sigma_H at the same frequency, q = w/2, from f1.json);  T = (E - m)/q ~ v/2c')
SL = {}
for run, ttl, xk in (('V1', 'A. speed scan, th = 0.1 (u = momentum / mass = gamma v/c)', 'u'), ('V2', 'B. speed scan, th = 0.0125', 'u'),
                     ('T1', 'C. mass scan at u = 0.125 (v = 0.124 c)', 'th'), ('T2', 'D. mass scan at u = 0.0078', 'th')):
    say(f'\n== {ttl} ==')
    for rule in P.RULES:
        rows = scan(run, rule)
        say(f'   {rule}')
        table(rows, rule)
        if len(rows) >= 4:
            x = [r['job']['u'] if xk == 'u' else r['th'] for r in rows]
            s = {k: slope(x, [r[k] for r in rows]) for k in ('sigma_G', 'sigma_Y', 'sigma_H', 'sigma_X', 'sigma_tot')}
            SL[(run, rule)] = s
            say(f"      log-slopes in {xk} over the last 4 points: G {s['sigma_G']:+.3f}   Y {s['sigma_Y']:+.3f}   H {s['sigma_H']:+.3f}   X {s['sigma_X']:+.3f}   total {s['sigma_tot']:+.3f}")

say('\n== E. bending geometry (68 deg from the columns, M = 16.125, m_in = 15), th = 0.1 ==')
Cc = {}
for rule in P.RULES:
    for r in scan('C', rule):
        u = r['job']['u']
        ref = [a for a in scan('V1', rule) if abs(a['job']['u']/u - 1) < 1e-9]
        rx = r['sigma_X']/ref[0]['sigma_X'] if ref else float('nan')
        rh = r['sigma_H']/ref[0]['sigma_H'] if ref else float('nan')
        Cc.setdefault(rule, []).append((r['sigma_G_tr']/r['q'], rx, rh))
        say(f"   {rule} u {u:.4e} v {r['v']:.4e} angle {math.degrees(math.acos(r['cosphi'])):.1f} deg: sigma_G_tr/q {r['sigma_G_tr']/r['q']:.4f}   sigma_X {r['sigma_X']:.3e} ({rx:.2f} x along the columns)   "
            f"sigma_H {r['sigma_H']:.3e} ({rh:.2f} x)   sigma_Y {r['sigma_Y']:.3e}")
say('\n== F. single open channel (N = 256), S-cos-16, th = 0.1 ==')
Dr = scan('D', 'S-cos-16')
for r in Dr:
    say(f"   u {r['job']['u']:.0e} v {r['v']:.3e}: R0 (2N+1)^2 = {r['R0']*(2*r['N'] + 1)**2:.5f}   1 - T0 = {1 - r['T0']:.4e}   sigma_X {r['sigma_X']:.3e}   sigma_H {r['sigma_H']:.3e}   iterations {r['iters']}, residual {r['resid']:.1e}")

# ---------------------------------------------------------------- registered comparisons
say('\n== registered comparisons ==')
main = [r for r in allr if r['job']['run'] in ('V1', 'V2', 'T1', 'T2')]
g = [r['sigma_G']/r['q'] for r in main if r['q'] <= 0.0125]
say(f"   P1 sigma_G/q, runs with q <= 0.0125: {min(g):.5f} .. {max(g):.5f} (registered within 5 % of 0.3077): {chk('P1 sigma_G/q', all(abs(x/0.3077 - 1) < 0.05 for x in g))}")
s = [SL[('V1', r)]['sigma_G'] for r in P.RULES]
say(f"   P1 slope of sigma_G in u (V1): {[round(x, 4) for x in s]} (1 +- 0.05): {chk('P1 slope', all(abs(x - 1) < 0.05 for x in s))}")
s = [SL[(run, r)]['sigma_X'] for run in ('V1', 'V2') for r in P.RULES]
say(f"   P2 slope of sigma_X in u, last decade of V1 (12, 16), V2 (12, 16): {[round(x, 3) for x in s]} (2 +- 0.3): {chk('P2 X falls like v^2 at fixed th', all(abs(x - 2) < 0.3 for x in s))}")
say(f"   P2r rival (floor independent of speed at fixed th, slope within +-0.15): {'holds' if all(abs(x) < 0.15 for x in s) else 'rejected'}")
mx = max(r['sigma_X']/P.FX[r['rule']] for r in main)
say(f"   P2b largest sigma_X / F_X(massless) over the four scans: {mx:.3f} (registered <= 1.5): {chk('P2b X <= 1.5 F_X', mx <= 1.5)};  largest sigma_X {max(r['sigma_X'] for r in main):.3e} (bound 2.3e-6)")
s = [SL[(run, r)]['sigma_X'] for run in ('T1', 'T2') for r in P.RULES]
say(f"   P3 slope of sigma_X in th, last decade of T1 (12, 16), T2 (12, 16): {[round(x, 3) for x in s]} (within +-0.15): {chk('P3 X independent of th at fixed u', all(abs(x) < 0.15 for x in s))}")
rat = [(run, rule, scan(run, rule)[-1]['sigma_X']/(P.FX[rule]*T_of(scan(run, rule)[-1]['job']['u'])**2)) for run in ('T1', 'T2') for rule in P.RULES]
say(f"   P3 sigma_X / (F_X T^2) at the smallest th: " + ', '.join(f'{a} {b} {c:.3g}' for a, b, c in rat) + f" (0.1 .. 10): {chk('P3 X = F_X T^2 x O(1)', all(0.1 <= c <= 10 for _a, _b, c in rat))}")
s = [SL[(run, r)]['sigma_H'] for run in ('V1', 'V2') for r in P.RULES]
say(f"   P4 slope of sigma_H in u, last decade of V1, V2: {[round(x, 3) for x in s]} (1 +- 0.2): {chk('P4 H linear in v', all(abs(x - 1) < 0.2 for x in s))}")
s = [SL[(run, r)]['sigma_H'] for run in ('T1', 'T2') for r in P.RULES]
say(f"   P4 slope of sigma_H in th, last decade of T1 (12, 16), T2 (12, 16): {[round(x, 3) for x in s]} (0.5 +- 0.15): {chk('P4 H ~ th^1/2', all(abs(x - 0.5) < 0.15 for x in s))}")
rat = [(run, rule, scan(run, rule)[-1]['sigma_H']/(T_of(scan(run, rule)[-1]['job']['u'])*P.CH[rule]*math.sqrt(scan(run, rule)[-1]['w']/2))) for run in ('T1', 'T2') for rule in P.RULES]
say(f"   P4 sigma_H / (T c_H sqrt(w/2)) at the smallest th: " + ', '.join(f'{a} {b} {c:.3f}' for a, b, c in rat) + f" (0.3 .. 3): {chk('P4 H value', all(0.3 <= c <= 3 for _a, _b, c in rat))}")
yok = all(r['sigma_Y'] <= r['sigma_G'] for r in main)
s = [SL[('V1', r)]['sigma_Y'] for r in P.RULES]
say(f"   P5 sigma_Y <= sigma_G in every run: {yok}; slope of sigma_Y in u (V1 last decade): {[round(x, 3) for x in s]} (>= 0.8): {chk('P5 Y', yok and all(x >= 0.8 for x in s))}")
r0 = [r['R0']*(2*r['N'] + 1)**2 for r in Dr if r['job']['u'] <= 0.01]
say(f"   P6 single channel R0 (2N+1)^2 at u <= 0.01: {[round(x, 5) for x in r0]} (1 within 10 %): {chk('P6 no enhanced reflection of slow packets', len(r0) == 3 and all(abs(x - 1) < 0.1 for x in r0))}")
s = [SL[('V1', r)]['sigma_tot'] for r in P.RULES]
say(f"   P6 slope of the total non-forward loss in u (V1 last decade): {[round(x, 3) for x in s]} (>= 0.9): {chk('P6 total loss vanishes with speed', all(x >= 0.9 for x in s))}")
gt = [c[0] for rule in P.RULES for c in Cc.get(rule, [])]
fx = [c[1] for rule in P.RULES for c in Cc.get(rule, [])]
fh = [c[2] for rule in P.RULES for c in Cc.get(rule, [])]
say(f"   P7 bending geometry: sigma_G_tr/q {min(gt):.4f} .. {max(gt):.4f} (0.2723 within 15 %): {chk('P7 G_tr', all(abs(x/0.2723 - 1) < 0.15 for x in gt))};  sigma_X ratio to along-the-columns {min(fx):.2f} .. {max(fx):.2f}, "
    f"sigma_H ratio {min(fh):.2f} .. {max(fh):.2f} (within a factor 2): {chk('P7 X, H', all(0.5 <= x <= 2 for x in fx + fh))}")
if V:
    say(f"   rest state after 50 ticks: {V['r3']:.1e} (<= 1e-12): {chk('rest state exact', V['r3'] <= 1e-12)};   th = 0 regression: {V['r0']:.1e} (<= 1e-6): {chk('regression th = 0', V['r0'] <= 1e-6)}")

# ---------------------------------------------------------------- post-hoc
say('\n' + '='*100 + '\nPOST-HOC (designed after the registered runs were seen; nothing below was registered)\n' + '='*100)
say('Why: sigma_X is neither F_X T^2 nor F_X: it depends on x = u / th (speed over mass-in-cell-units).  Registered runs with th <= 0.0125 and the post-hoc grid (PH):')
small = [r for r in allr + PH if r['th'] <= 0.0126 and r['job']['run'] in ('V2', 'T1', 'T2', 'PH')]
pts = {}
for r in small:
    pts.setdefault((round(r['th'], 10), round(r['job']['u'], 10)), {})[r['rule']] = r
say('      th          u           x = u/th    sigma_X/F_X (12)  (16)      sigma_H/(T H0) (12)  (16)     sigma_H/T (12)   (16)       sigma_Y (12)')
XS = []
for (th, u), d in sorted(pts.items(), key=lambda kv: kv[0][1]/kv[0][0]):
    if len(d) < 2:
        continue
    a, b = d['S-cos-12'], d['S-cos-16']
    T = T_of(u)
    row = dict(th=th, u=u, x=u/th, gx12=a['sigma_X']/P.FX['S-cos-12'], gx16=b['sigma_X']/P.FX['S-cos-16'], h12=a['sigma_H']/(T*massless_H('S-cos-12', a['w']/2)),
               h16=b['sigma_H']/(T*massless_H('S-cos-16', b['w']/2)), ht12=a['sigma_H']/T, ht16=b['sigma_H']/T, y12=a['sigma_Y'], q=a['q'])
    XS.append(row)
    say(f"      {th:.4e}  {u:.4e}  {u/th:9.3f}   {row['gx12']:.4f}            {row['gx16']:.4f}    {row['h12']:.3f}                {row['h16']:.3f}    {row['ht12']:.3e}        {row['ht16']:.3e}  {row['y12']:.3e}")
big = [r for r in XS if r['x'] >= 100]
lowx = [r for r in XS if r['x'] <= 0.35]
mid = [r for r in XS if 1.2 <= r['x'] <= 2.6]
say(f"   x >= 100 ({len(big)} points, x up to {max(r['x'] for r in big):.0f}, th down to {min(r['th'] for r in big):.2e}): sigma_X/F_X = {min(r['gx12'] for r in big):.4f} .. {max(r['gx12'] for r in big):.4f} (S-cos-12), "
    f"{min(r['gx16'] for r in big):.4f} .. {max(r['gx16'] for r in big):.4f} (S-cos-16): the massless floor at full strength")
if lowx:
    say(f"   x <= 0.35 ({len(lowx)} points): sigma_X/(F_X x^2) = {min(r['gx12']/r['x']**2 for r in lowx):.3f} .. {max(r['gx12']/r['x']**2 for r in lowx):.3f} (12), "
        f"{min(r['gx16']/r['x']**2 for r in lowx):.3f} .. {max(r['gx16']/r['x']**2 for r in lowx):.3f} (16): suppressed like v^2 only below v/c ~ th")
for lo, hi in ((0.6, 0.65), (1.2, 1.3), (2.4, 2.6), (4.9, 5.1), (9.9, 10.1), (19, 21), (39, 41)):
    sel = [r for r in XS if lo <= r['x'] <= hi]
    if len(sel) >= 2:
        say(f"   same x = {sel[0]['x']:.3g} at th = " + ', '.join(f"{r['th']:.2e}" for r in sel) + ':  sigma_X/F_X (12) = ' + ', '.join(f"{r['gx12']:.3f}" for r in sel)
            + ';  sigma_H/(T H0) (12) = ' + ', '.join(f"{r['h12']:.2f}" for r in sel))
hbig = [r for r in XS if r['x'] >= 10]
hsm = [r for r in XS if r['x'] < 10]
say(f"   H valleys: sigma_H/(T H0) for x >= 10: {min(r['h12'] for r in hbig):.3f} .. {max(r['h12'] for r in hbig):.3f} (12), {min(r['h16'] for r in hbig):.3f} .. {max(r['h16'] for r in hbig):.3f} (16);  "
    f"for x < 10: {min(r['h12'] for r in hsm):.2f} .. {max(r['h12'] for r in hsm):.2f} (12), {min(r['h16'] for r in hsm):.2f} .. {max(r['h16'] for r in hsm):.2f} (16)")
say('   H valleys at fixed u (post-hoc): sigma_H/T against th; E = sigma_H/T - h_inf x massless sigma_H(w/2), h_inf = the value at the largest x')
HINF = {k: sorted(XS, key=lambda r: r['x'])[-1]['h%d' % k] for k in (12, 16)}
PEX = {}
for u in sorted({r['u'] for r in XS}, reverse=True):
    rr = sorted([r for r in XS if r['u'] == u], key=lambda r: -r['th'])
    if len(rr) < 3:
        continue
    for k in (12, 16):
        E = [r['ht%d' % k]*(1 - HINF[k]/r['h%d' % k]) for r in rr]
        line = f"      u {u:.4e} S-cos-{k}: " + '  '.join(f"x {r['x']:.3g}: {r['ht%d' % k]:.3e} (E {e:.2e})" for r, e in zip(rr, E))
        tail = [(r['x'], e) for r, e in zip(rr, E) if r['x'] >= 4.9 and e > 0]
        if len(tail) >= 3 and u < 0.05:
            p = float(np.polyfit(np.log([t[0] for t in tail]), np.log([t[1] for t in tail]), 1)[0])
            PEX[(u, k)] = p
            line += f"   | E ~ x^{p:+.2f} for x >= 5"
        say(line)
summ['excess_slopes'] = {f'{u}|{k}': p for (u, k), p in PEX.items()}
say('   H valleys, speed dependence at u >> th: K = sigma_H / (massless sigma_H at the same frequency) at the largest x reached for each u  (registered law: K = T)')
KEFF = {12: [], 16: []}
for u in sorted({r['u'] for r in XS}, reverse=True):
    rr = sorted([r for r in XS if r['u'] == u], key=lambda r: r['x'])
    if len(rr) < 3:
        continue
    r, rp = rr[-1], rr[-2]
    T = T_of(u)
    for k in (12, 16):
        KEFF[k].append((u, r['x'], r['h%d' % k]*T, rp['h%d' % k]*T))
    say(f"      u {u:.4e} (T {T:.4e}), x = {r['x']:.3g}: K = {r['h12']*T:.4f} (12), {r['h16']*T:.4f} (16);   at half that x: {rp['h12']*T:.4f}, {rp['h16']*T:.4f}")
KLOW = {k: max(v[2] for v in KEFF[k] if v[0] < 0.04 and v[1] >= 4.9) for k in (12, 16)}
say(f"      K stops falling with speed below u ~ 0.03: largest K at u < 0.04, x >= 5: {KLOW[12]:.4f} (12), {KLOW[16]:.4f} (16); at the two lowest speeds it is still rising with x (not converged)")
summ['K_eff'] = KEFF
worstHT = {12: max(r['ht12'] for r in XS), 16: max(r['ht16'] for r in XS)}
say(f"   largest sigma_H/T anywhere at th <= 0.0125: {worstHT[12]:.3e} (12), {worstHT[16]:.3e} (16)")
th01 = {rule: [r['sigma_X']/T_of(r['job']['u'])**2 for r in scan('V1', rule)[-4:]] for rule in P.RULES}
say(f"   th = 0.1: sigma_X/T^2 over the last decade = {min(th01['S-cos-12']):.3e} .. {max(th01['S-cos-12']):.3e} (12), {min(th01['S-cos-16']):.3e} .. {max(th01['S-cos-16']):.3e} (16)")
yv1 = {rule: [r['sigma_Y']/r['job']['u'] for r in scan('V1', rule)[-3:]] for rule in P.RULES}
say(f"   Y valley: th = 0.1, last three speeds: sigma_Y/u = {', '.join(f'{x:.3e}' for x in yv1['S-cos-12'])} (12), {', '.join(f'{x:.3e}' for x in yv1['S-cos-16'])} (16);  "
    f"small th (T1): sigma_Y/q^3 = " + ', '.join(f"{r['sigma_Y']/r['q']**3:.4f}" for r in scan('T1', 'S-cos-12')[-4:]) + ' (massless: 0.0478)')

# ---------------------------------------------------------------- arithmetic
say('\n' + '='*100 + '\nARITHMETIC ON THE MEASURED LAWS (not measurements; registered formulas unless marked post-hoc)\n' + '='*100)
lP, lamC, c = 1.616e-35, 1.3214e-15, 2.998e8
kC = 2*math.pi*lP/lamC
thN = kC/2
vE, OmE = 2.978e4, 1.991e-7
uE = (vE/c)/math.sqrt(1 - (vE/c)**2)
qE, TE = kC*uE, T_of(uE)
say(f"   nucleon, Planck cells: th = {thN:.3e}, Earth orbital speed: u = {uE:.3e}, q = {qE:.2e}, T = {TE:.3e}, x = u/th = {uE/thN:.1e}  (simulated: th down to {min(r['th'] for r in allr):.1e}, v down to {min(r['v'] for r in main):.1e} c, x up to {max(r['x'] for r in XS):.0f})")
yr = 3.156e7
res = {}
for rule in P.RULES:
    k = 12 if rule.endswith('12') else 16
    gx = max(r['gx%d' % k] for r in big)
    hinf = [r['h%d' % k] for r in sorted(big, key=lambda r: r['x'])][-1]
    sG, sX = qE/4, gx*P.FX[rule]
    sH_reg = hinf*TE*P.CH[rule]*math.sqrt(2*thN)
    sH = KLOW[k]*P.CH[rule]*math.sqrt(2*thN)
    sH_worst = worstHT[k]*TE
    tot = sG + sX + sH
    say(f"   {rule}: same valley q/4 = {sG:.1e};  X/M = {gx:.3f} x F_X = {sX:.3e};  H (post-hoc law, speed-independent) = {KLOW[k]:.3f} c_H sqrt(2 th) = {sH:.1e}  [registered law {hinf:.2f} T c_H sqrt(2 th) = {sH_reg:.1e}];  Y ~ 0.048 q^3 = {0.048*qE**3:.0e}")
    say(f"      kappa(nucleon) = {tot:.3e} per radian  ->  Earth heating bound 2.3e-6 / kappa = {P.BOUND/tot:.0f}   (kinetic energy at stake; heat {tot*2.08e19/1e12:.2f} TW of 47 TW)")
    say(f"      H channel with the rest energy at stake: bound 2.3e-6 (v/c)^2 = {P.BOUND*(vE/c)**2:.2e}; sigma_H = {sH:.1e} -> margin {P.BOUND*(vE/c)**2/sH:.1e};  "
        f"lifetime of a nucleon against conversion into the massless H valleys = 1/(2 sigma_H Omega (v/c)^2) = {1/(2*sH*OmE*(vE/c)**2)/yr:.1e} yr "
        f"= {1/(2*sH*OmE*(vE/c)**2)/yr/9.0e29:.1e} x the SNO+ limit on invisible neutron decay (9.0e29 yr, arXiv:2205.06400, looked up)")
    say(f"      (with the registered law T c_H sqrt(2 th): sigma_H {sH_reg:.1e}, lifetime {1/(2*sH_reg*OmE*(vE/c)**2)/yr:.1e} yr;  H heat if the rest energy were deposited in the Earth: {sH*2.08e19*(c/vE)**2/1e12:.3f} TW)")
    OmM, vM = 2.662e-6, 1022.0
    d_reg = 4*sX*OmM*(vM/c)**2*yr
    d_sun = 6*sX*OmE*(vE/c)**2*yr
    d_earth = 4*sX*OmE*(vE/c)**2*yr
    say(f"      drag (registered: Moon in the Earth's field): da/a = 4 kappa Omega (v/c)^2 = {d_reg:.1e} per yr; lunar-ranging bound 1.5e-14 per yr -> margin {1.5e-14/d_reg:.0f}")
    say(f"      drag (post-hoc: both bodies cross the SUN's mesh gradient at 29.8 km/s; differential drag on the Moon's orbit 1.5 x): da/a = 6 kappa Omega_E (V_E/c)^2 = {d_sun:.1e} per yr "
        f"-> margin {1.5e-14/d_sun:.1f} against 1.5e-14 ({7.6e-14/d_sun:.0f} against the 7.6e-14 used in sim_edge);  Earth's own orbit: {d_earth:.1e} per yr")
    res[rule] = dict(gx=gx, hinf=hinf, K_low=KLOW[k], sigma_H_registered_law=sH_reg, sigma_G=sG, sigma_X=sX, sigma_H=sH, sigma_H_worst=sH_worst, kappa=tot, margin_heating=P.BOUND/tot, margin_H_rest=P.BOUND*(vE/c)**2/sH,
                     lifetime_H_yr=1/(2*sH*OmE*(vE/c)**2)/yr, lifetime_H_worst_yr=1/(2*sH_worst*OmE*(vE/c)**2)/yr, drag_moon_earthfield=d_reg, drag_moon_sunfield=d_sun, drag_earth_orbit=d_earth)
say('   extrapolation: th 16 decades and u/th 12 decades beyond the scans; X/M uses the measured saturation at u >> th, H the post-hoc speed-independent law seen for u = 0.008 .. 0.03, u/th = 5 .. 40 (two decades of speed short of the nucleon).')
say('   not covered: 2D, one isolated start, a nucleon treated as one elementary massive packet (its constituents are relativistic); whether an H-valley excitation would count as an invisible decay is an assumption.')
n_ok = sum(ok for _n, ok in checks)
say(f"\ng1: {n_ok} of {len(checks)} registered comparisons as registered; not: " + ('; '.join(n for n, ok in checks if not ok) or 'none'))
open(os.path.join(HERE, 'results', 'g1.txt'), 'w').write('\n'.join(out) + '\n')
json.dump(dict(summary=summ, checks=checks, slopes={f'{a}|{b}': v for (a, b), v in SL.items()}, grid=XS, nucleon=res, missing=missing), open(os.path.join(HERE, 'results', 'g1.json'), 'w'), indent=1)
