"""Plan F report: results/f1.txt, f1.json.  Registered comparisons F1-F7 (f_prereg.py) first; arithmetic on fitted laws after, marked."""
import glob, json, math, os
import numpy as np
import f_runs as RN

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
BOUND = 2.3e-6
lines, checks, data = [], [], {}


def say(s=''):
    print(s, flush=True); lines.append(s)


def check(label, ok):
    checks.append((label, bool(ok))); return 'as registered' if ok else 'NOT as registered'


def slope(q, s):
    q, s = np.array(q), np.array(s)
    return float(np.polyfit(np.log(q), np.log(s), 1)[0])


runs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(RES, 'runs', '*.json'))}
J = RN.jobs()
missing = [j['name'] for j in J if j['name'] not in runs]
alg = json.load(open(os.path.join(RES, 'prereg_algebra.json')))
say(f"== F1 seam scattering in the frequency domain: {len(runs)} runs of {len(J)} registered; missing: {missing or 'none'} ==")
say(f"   pre-registration written {open(os.path.join(RES, 'prereg_written.txt')).read().strip()}, runs started {open(os.path.join(RES, 'runs_started.txt')).read().strip()}")
say(f"   largest |flux balance| {max(abs(r['balance']) for r in runs.values()):.1e}; largest solver residual {max(max(r['resid']) for r in runs.values()):.1e}; "
    f"most iterations {max(max(r['iters']) for r in runs.values())}; solver time {sum(r['seconds'] for r in runs.values())/60:.1f} core-minutes")
say('   validation (results/validate.txt): ' + json.dumps(json.load(open(os.path.join(RES, 'validate.json')))))
v2 = os.path.join(RES, 'validate2.json')
if os.path.exists(v2):
    say('   validation addendum: ' + json.dumps(json.load(open(v2))))

# ------------------------------------------------------------------ run A
say('\n== A. wave along the columns, ring M = 4.125 wavelengths, q halved from 0.4: cells per start ==')
A, last = {}, {}
for rule in RN.RULES_A:
    rs = sorted([r for n, r in runs.items() if n.startswith(f'A_{rule}_n')], key=lambda r: -r['q'])
    A[rule] = rs
    say(f"   {rule}   (D_pi {alg[rule]['D_pi']:.3e}, D_+-pi/2 {alg[rule]['D_+pi/2']:.3e} each)")
    say('      q           N        sigma_G/q   sigma_Y     sigma_H     sigma_X     H+X         R0(2N+1)^2')
    for r in rs:
        say(f"      {r['q']:.4e}  {r['N']:8d}  {r['sigma_G']/r['q']:.5f}     {r['sigma_Y']:.3e}   {r['sigma_H']:.3e}   {r['sigma_X']:.3e}   {r['sigma_inter']:.3e}   {r['R0']*(2*r['N'] + 1)**2:.4f}")
    dec = [r for r in rs if r['q'] <= 10.1*rs[-1]['q']]
    q = [r['q'] for r in dec]
    yy = [r for r in dec if r['sigma_Y'] > 1e-13]
    last[rule] = dict(qmin=rs[-1]['q'], n=len(dec), sG=slope(q, [r['sigma_G'] for r in dec]), sH=slope(q, [r['sigma_H'] for r in dec]),
                      sX=slope(q, [r['sigma_X'] for r in dec]), sI=slope(q, [r['sigma_inter'] for r in dec]),
                      sY=slope([r['q'] for r in yy], [r['sigma_Y'] for r in yy]) if len(yy) > 1 else float('nan'),
                      sY_all=slope([r['q'] for r in rs if r['sigma_Y'] > 1e-13], [r['sigma_Y'] for r in rs if r['sigma_Y'] > 1e-13]),
                      FX=rs[-1]['sigma_X'], FX_lo=min(r['sigma_X'] for r in dec), FX_hi=max(r['sigma_X'] for r in dec),
                      cH=float(np.mean([r['sigma_H']/math.sqrt(r['q']) for r in dec])), cH_lo=min(r['sigma_H']/math.sqrt(r['q']) for r in dec),
                      cH_hi=max(r['sigma_H']/math.sqrt(r['q']) for r in dec), G_over_q=rs[-1]['sigma_G']/rs[-1]['q'])
    l = last[rule]
    say(f"      last decade ({l['n']} points, q down to {l['qmin']:.2e}): log-slopes  G {l['sG']:+.4f}   H {l['sH']:+.4f}   X {l['sX']:+.4f}   H+X {l['sI']:+.4f}   Y {l['sY']:+.3f} (Y over all q above 1e-13: {l['sY_all']:+.3f})")
data['A_last_decade'] = last
say()
say(f"   F1 slope of sigma_G within 1 +- 0.05 for every rule: {[round(last[r]['sG'], 4) for r in RN.RULES_A]}: " + check('F1 intra-valley slope 1', all(abs(last[r]['sG'] - 1) < 0.05 for r in RN.RULES_A)))
qc = min(len(A[r]) for r in RN.RULES_A) - 1
ratio = [A[r][qc]['sigma_G']/A['reflect'][qc]['sigma_G'] for r in RN.RULES_A[1:]]
say(f"   F1 sigma_G(S rule)/sigma_G(reflect) at q = {A['reflect'][qc]['q']:.2e}: {[round(x, 4) for x in ratio]} (registered 0.5 within 5 %): " + check('F1 splice / reflect = 1/2', all(abs(x/0.5 - 1) < 0.05 for x in ratio)))
sp = [A[r][i]['sigma_G']/A[r][i]['q'] for r in RN.RULES_A[1:] for i in range(len(A[r])) if A[r][i]['q'] <= 0.0032 and i <= qc]
say(f"   F1 S rules agree at q <= 0.003: sigma_G/q between {min(sp):.5f} and {max(sp):.5f} (registered within 3 %): " + check('F1 S rules agree within 3 %', max(sp)/min(sp) < 1.03))
say(f"   F4 H-valley slope in (0.35, 0.65): {[round(last[r]['sH'], 3) for r in RN.RULES_A]}: " + check('F4 H slope 1/2', all(0.35 < last[r]['sH'] < 0.65 for r in RN.RULES_A)))
say(f"   F5 X/M-valley slope in (-0.15, 0.15): {[round(last[r]['sX'], 4) for r in RN.RULES_A]}: " + check('F5 X slope 0 (floor), run A', all(abs(last[r]['sX']) < 0.15 for r in RN.RULES_A)))
cx = {r: last[r]['FX']/alg[r]['D_pi'] for r in RN.RULES_A}
say(f"   F5 floor / D_pi: " + ', '.join(f'{r} {cx[r]:.3f}' for r in RN.RULES_A) + '  (registered 0.1 .. 3): ' + check('F5 floor / D_pi in (0.1, 3)', all(0.1 < v < 3 for v in cx.values())))
say(f"   F6 Y-valley slope >= 2.5 (above 1e-13): {[round(last[r]['sY_all'], 3) for r in RN.RULES_A]}: " + check('F6 Y slope >= 2.5', all(last[r]['sY_all'] >= 2.5 for r in RN.RULES_A)))
say(f"   F7 rival (no floor: every inter-valley slope >= 0.7): H+X slopes {[round(last[r]['sI'], 3) for r in RN.RULES_A]}: " + check('F7 rival: no floor', all(last[r]['sI'] >= 0.7 for r in RN.RULES_A)))

# ------------------------------------------------------------------ run B
say('\n== B. ring width (M wavelengths around the ring), wave along the columns ==')
say('   rule       q_target    M        N        sigma_G/q   sigma_G_tr/q  sigma_H     sigma_X     sigma_H/sqrt(q)')
B = {}
for rule in ('S-cos-8', 'S-cos-16', 'reflect'):
    for qt in (0.0125, 0.0015625):
        for M in (4.125, 8.125, 16.125, 32.125, 64.125):
            r = runs.get(f'B_{rule}_M{M}_q{qt}')
            if r is None:
                continue
            B[(rule, qt, M)] = r
            say(f"   {rule:9s}  {qt:<9}  {M:7.3f}  {r['N']:7d}  {r['sigma_G']/r['q']:.5f}     {r['sigma_G_tr']/r['q']:.5f}       {r['sigma_H']:.3e}   {r['sigma_X']:.3e}   {r['sigma_H']/math.sqrt(r['q']):.3e}")
Mmax = max(M for (_r, _q, M) in B)
gq = {r: B[(r, 0.0015625, Mmax)]['sigma_G']/B[(r, 0.0015625, Mmax)]['q'] for r in ('S-cos-8', 'S-cos-16', 'reflect')}
say(f"   F2 sigma_G/q at q = 0.0016, M = {Mmax}: S-cos-8 {gq['S-cos-8']:.4f}, S-cos-16 {gq['S-cos-16']:.4f} (registered 0.25 within 20 %), reflect {gq['reflect']:.4f} (0.5 within 20 %): "
    + check('F2 sigma_G/q = 1/4 (1/2 reflect)', abs(gq['S-cos-8']/0.25 - 1) < 0.2 and abs(gq['S-cos-16']/0.25 - 1) < 0.2 and abs(gq['reflect']/0.5 - 1) < 0.2))
for rule in ('S-cos-16', 'reflect'):
    r = B[(rule, 0.0015625, Mmax)]
    N = r['N']
    pred = 1/(4*N*N) if rule != 'reflect' else None
    up = [(m, c, f) for m, c, f in r['chan_up'] if m != 0]
    lo = [(m, c, f) for m, c, f in r['chan_lo'] if m != 0]
    if rule != 'reflect':
        ru, rl = [f*4*N*N*c for _m, c, f in up], [f*4*N*N*c for _m, c, f in lo]
        inner = [x for (m, c, f), x in zip(up + lo, ru + rl) if c > 0.3]
        say(f"   angular distribution, {rule}, M = {Mmax}: channel fraction x 4 N^2 cos(theta) (analytic: 1 in every channel, up and down): "
            f"channels with cos(theta) > 0.3: {min(inner):.3f} .. {max(inner):.3f} ({len(inner)} channels); all {len(ru + rl)} channels: {min(ru + rl):.3f} .. {max(ru + rl):.3f}")
        data['angular'] = dict(N=N, up=up, lo=lo)
    born = sum(1/c for _m, c, _f in up + lo)/(2*N)*(1 if rule != 'reflect' else 2)
    say(f"   {rule}: Born sum over the open channels (1/(2N)) sum 1/cos(theta) {'x 2' if rule == 'reflect' else ''} = {born/r['q']:.4f} q; solved {(r['sigma_G'] - r['R0']*N)/r['q']:.4f} q (without the incident-channel reflection)")
xs = {rule: [B[(rule, qt, M)]['sigma_X'] for qt in (0.0125, 0.0015625) for M in (4.125, 8.125, 16.125, 32.125, 64.125) if (rule, qt, M) in B] for rule in ('S-cos-8', 'S-cos-16', 'reflect')}
say('   sigma_X over all ring widths and both q: ' + ', '.join(f'{r} {min(v):.3e} .. {max(v):.3e}' for r, v in xs.items()))
data['B_sigmaX_range'] = {r: (min(v), max(v)) for r, v in xs.items()}

# ------------------------------------------------------------------ run D
say('\n== D. single open channel (N = 256 fixed), S-cos-16 ==')
for qt in (1e-2, 1e-3, 1e-4, 1e-5):
    r = runs.get(f'D_q{qt}')
    if r:
        say(f"   q {qt:<7}: R0 (2N+1)^2 = {r['R0']*(2*256 + 1)**2:.5f}   1 - T0 = {1 - r['T0']:.4e} (2/(2N+1) - ... : {1 - 4*256*257/513**2:.4e})   sigma_X {r['sigma_X']:.3e}  sigma_H {r['sigma_H']:.3e}")
rD = [runs[f'D_q{qt}']['R0']*513**2 for qt in (1e-3, 1e-4, 1e-5) if f'D_q{qt}' in runs]
say(f"   F2 Fresnel reflection of the index step N -> N + 1: R0 (2N+1)^2 at q <= 1e-3 = {[round(x, 5) for x in rD]} (registered 1 within 10 %): " + check('F2 Fresnel 1/(2N+1)^2', all(abs(x - 1) < 0.1 for x in rD)))

# ------------------------------------------------------------------ run C
say('\n== C. bending geometry: oblique incidence, angle phi from the columns (90 deg = across the columns) ==')
say('   rule       M        q          m_in  phi/deg  sigma_G_tr/q  sigma_G/q   1/4+sin^2/2   sigma_Y     sigma_H     sigma_X')
C = []
for n, r in sorted(runs.items(), key=lambda kv: (kv[1]['job'].get('M', 0), kv[1]['rule'], -kv[1]['q'], kv[1]['m_in'])):
    if r['job']['run'] != 'C':
        continue
    phi = math.degrees(math.atan2(r['sinphi'], r['cosphi']))
    C.append((r, phi))
    say(f"   {r['rule']:9s}  {r['job']['M']:7.3f}  {r['q']:.4e}  {r['m_in']:3d}   {phi:6.2f}   {r['sigma_G_tr']/r['q']:.5f}       {r['sigma_G']/r['q']:.5f}     {0.25 + 0.5*r['sinphi']**2:.4f}       {r['sigma_Y']:.3e}   {r['sigma_H']:.3e}   {r['sigma_X']:.3e}")
tr = [r['sigma_G_tr']/r['q'] for r, _p in C]
hi = [r['sigma_G_tr']/r['q'] for r, p in C if p >= 60]
say(f"   F3 sigma_G_tr/q at every angle: {min(tr):.4f} .. {max(tr):.4f} (registered 0.25 within 25 %): " + check('F3 sigma_tr = q/4 at every angle', all(abs(x/0.25 - 1) < 0.25 for x in tr)))
say(f"   F3 rival 1/4 + sin^2(phi)/2 rejected if sigma_G_tr/q < 0.45 at phi >= 60 deg: values {min(hi):.4f} .. {max(hi):.4f}: " + check('F3 no Aharonov-Bohm excess (interference cancels it)', max(hi) < 0.45))
say('   q scan at phi = 68 deg (M = 16.125, m_in = 15):')
Cq = {}
for rule in ('S-cos-8', 'S-cos-12', 'S-cos-16'):
    rs = sorted([r for n, r in runs.items() if n.startswith(f'Cq_{rule}_n')], key=lambda r: -r['q'])
    dec = [r for r in rs if r['q'] <= 10.1*rs[-1]['q']]
    q = [r['q'] for r in dec]
    Cq[rule] = dict(sGtr=slope(q, [r['sigma_G_tr'] for r in dec]), sX=slope(q, [r['sigma_X'] for r in dec]), sH=slope(q, [r['sigma_H'] for r in dec]),
                    FX=rs[-1]['sigma_X'], Gtr=rs[-1]['sigma_G_tr']/rs[-1]['q'], qmin=rs[-1]['q'], cH=rs[-1]['sigma_H']/math.sqrt(rs[-1]['q']),
                    sY=slope([r['q'] for r in rs if r['sigma_Y'] > 1e-13], [r['sigma_Y'] for r in rs if r['sigma_Y'] > 1e-13]))
    say(f"      {rule}: q = " + ', '.join(f"{r['q']:.1e}" for r in rs))
    say(f"         sigma_G_tr/q = " + ', '.join(f"{r['sigma_G_tr']/r['q']:.4f}" for r in rs))
    say(f"         sigma_X      = " + ', '.join(f"{r['sigma_X']:.2e}" for r in rs))
    say(f"         sigma_H      = " + ', '.join(f"{r['sigma_H']:.2e}" for r in rs))
    say(f"         sigma_Y      = " + ', '.join(f"{r['sigma_Y']:.2e}" for r in rs))
    c = Cq[rule]
    say(f"         last decade: slopes G_tr {c['sGtr']:+.4f}, X {c['sX']:+.4f}, H {c['sH']:+.4f}; Y (all q above 1e-13) {c['sY']:+.3f}; sigma_X at q = {c['qmin']:.1e}: {c['FX']:.3e} (run A, along the columns: {last[rule]['FX']:.3e})")
data['Cq'] = Cq
say(f"   F3 slope of sigma_G_tr within 1 +- 0.1: {[round(c['sGtr'], 4) for c in Cq.values()]}: " + check('F3 bending-geometry slope 1', all(abs(c['sGtr'] - 1) < 0.1 for c in Cq.values())))
say(f"   F5 X/M floor also in the bending geometry (slope in (-0.15, 0.15)): {[round(c['sX'], 4) for c in Cq.values()]}: " + check('F5 X slope 0 (floor), bending geometry', all(abs(c['sX']) < 0.15 for c in Cq.values())))

# ------------------------------------------------------------------ verdict
say('\n== verdict rule (registered) ==')
ver = {}
for rule in ('S-cos-12', 'S-cos-16'):
    l = last[rule]
    lo = min(l['FX_lo'], Cq[rule]['FX']); hi = max(l['FX_hi'], Cq[rule]['FX'])
    if rule == 'S-cos-16':
        lo, hi = min(lo, min(xs[rule])), max(hi, max(xs[rule]))
    ver[rule] = dict(FX=l['FX'], lo=lo, hi=hi)
    say(f"   {rule}: floor declared: {abs(l['sX']) < 0.15}; sigma_X at q = {l['qmin']:.2e}: {l['FX']:.3e} cells per start; range over the last decade, the bending-geometry scan"
        f"{' and the ring widths of run B' if rule == 'S-cos-16' else ''}: {lo:.3e} .. {hi:.3e};  above 1e-6: {hi > 1e-6};  bound 2.3e-6 / floor = {BOUND/hi:.0f} .. {BOUND/lo:.0f}")
data['verdict'] = ver

say('\n' + '='*100 + '\nARITHMETIC ON THE FITTED LAWS (not measurements)\n' + '='*100)
say('   small-q law per start (= per radian of bend, b = 1 cell):  sigma(q) = F_X + c_H sqrt(q) + q/4   (+ Y ~ q^3)')
say('   rule         F_X (range)                      c_H (range over the last decade)        H+X equals q/4 at q =      F_X exceeds c_H sqrt(q) below q =')
for rule in RN.RULES_A:
    l = last[rule]
    qs = np.logspace(-12, 0, 4001)
    tot = l['FX'] + l['cH']*np.sqrt(qs)
    qx = qs[np.argmin(np.abs(tot - qs/4))]
    say(f"   {rule:11s}  {l['FX']:.3e} ({l['FX_lo']:.3e} .. {l['FX_hi']:.3e})   {l['cH']:.3e} ({l['cH_lo']:.3e} .. {l['cH_hi']:.3e})     {qx:.1e}                  {(l['FX']/l['cH'])**2:.1e}")
say('   Planck-size cells (1.616e-35 m), loss per radian of bend = F_X + c_H sqrt(q) + q/4 (massless law; the massive walk was NOT computed here):')
waves = (('sunlight, 500 nm', 500e-9), ('thermal infrared, 10 um', 10e-6), ('nucleon at 29.8 km/s (de Broglie 1.33e-11 m), IF the massless law applied', 1.33e-11))
for name, lam in waves:
    q = 2*math.pi*1.616e-35/lam
    say(f"      {name}: q = {q:.1e}")
    for rule in ('S-cos-8', 'S-cos-12', 'S-cos-16'):
        l = last[rule]
        k = l['FX'] + l['cH']*math.sqrt(q) + q/4
        say(f"         {rule}: floor {l['FX']:.2e} + H {l['cH']*math.sqrt(q):.1e} + intra {q/4:.1e} = {k:.2e}   -> {'below' if k < BOUND else 'ABOVE'} 2.3e-6 by a factor {max(k, BOUND)/min(k, BOUND):.1f}")
say(f"   extrapolation in q: the scans end at q = {last['S-cos-16']['qmin']:.1e}; sunlight is {math.log10(last['S-cos-16']['qmin']/(2*math.pi*1.616e-35/500e-9)):.0f} decades below; the law used there is the analytic one, confirmed over the scanned range only.")
L = np.array([8, 12, 16]); fx = np.array([last[f'S-cos-{l}']['FX'] for l in L])
sl = np.polyfit(np.log(L), np.log(fx), 1)
say(f"   raised cosine: F_X at L = 8, 12, 16: {fx[0]:.2e}, {fx[1]:.2e}, {fx[2]:.2e}; log-slope in L {sl[0]:.2f}; F_X / D_pi = {fx[0]/alg['S-cos-8']['D_pi']:.3f}, {fx[1]/alg['S-cos-12']['D_pi']:.3f}, {fx[2]/alg['S-cos-16']['D_pi']:.3f}")
say(f"      with D_pi from the rule algebra and the L = 16 ratio: L = 24 -> {alg['S-cos-24']['D_pi']*fx[2]/alg['S-cos-16']['D_pi']:.1e}, L = 32 -> {alg['S-cos-32']['D_pi']*fx[2]/alg['S-cos-16']['D_pi']:.1e} (not run)")
n_ok = sum(o for _l, o in checks)
say(f"\nf1: {n_ok} of {len(checks)} registered comparisons as registered; not: " + ('; '.join(l for l, o in checks if not o) or 'none'))
data['checks'] = [dict(label=l, as_registered=o) for l, o in checks]
data['A'] = {rule: [{k: r[k] for k in ('q', 'N', 'sigma_G', 'sigma_G_tr', 'sigma_Y', 'sigma_H', 'sigma_X', 'R0', 'balance')} for r in A[rule]] for rule in A}
data['B'] = [dict(rule=k[0], qt=k[1], M=k[2], q=r['q'], sigma_G=r['sigma_G'], sigma_G_tr=r['sigma_G_tr'], sigma_H=r['sigma_H'], sigma_X=r['sigma_X']) for k, r in B.items()]
data['C'] = [dict(rule=r['rule'], M=r['job']['M'], q=r['q'], phi=p, sigma_G_tr=r['sigma_G_tr'], sigma_G=r['sigma_G'], sigma_X=r['sigma_X'], sigma_H=r['sigma_H'], sigma_Y=r['sigma_Y']) for r, p in C]
json.dump(data, open(os.path.join(RES, 'f1.json'), 'w'), indent=1, default=float)
open(os.path.join(RES, 'f1.txt'), 'w').write('\n'.join(lines) + '\n')
