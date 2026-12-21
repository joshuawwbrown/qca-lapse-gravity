"""Plan W report: results/w1.txt, w1.json from results/runs, results/td.json, results/reg1d.json; rho = 0 references from
sim_floor/results/f1.json (massless) and sim_floor_massive/results/runs (massive), both read-only."""
import glob, json, math, os
import numpy as np
import w_prereg as P
import w_runs

HERE = os.path.dirname(os.path.abspath(__file__))
out, checks, summ = [], [], {}


def say(s=''):
    print(s, flush=True)
    out.append(s)


def chk(name, ok):
    checks.append((name, bool(ok)))
    return 'as registered' if ok else 'NOT as registered'


def slope(x, y, n=4):
    return float(np.polyfit(np.log(np.array(x[-n:], float)), np.log(np.array(y[-n:], float)), 1)[0])


rd = lambda fn: open(os.path.join(HERE, 'results', fn)).read().strip()
R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(HERE, 'results', 'runs', '*.json'))}
J = w_runs.jobs()
missing = [j['name'] for j in J if j['name'] not in R]
F1 = json.load(open(os.path.join(HERE, '..', 'sim_floor', 'results', 'f1.json')))['A']
G1 = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(HERE, '..', 'sim_floor_massive', 'results', 'runs', '*.json'))}


def ref(name):
    """stored rho = 0 reading of the same run (other folders), or None"""
    r = R[name]
    j = r['job']
    if j['run'] == 'A':
        row = [x for x in F1[j['rule']] if x['N'] == j['N']]
        return row[0] if row else None
    return G1.get(name)


on = {k: v for k, v in R.items() if v['job']['rho'] > 0}
off = {k[:-5]: v for k, v in R.items() if v['job']['rho'] == 0}
say(f"== W1 seam scattering with the Wilson gadget (rho = {P.RHO}): {len(R)} runs of {len(J)} registered ({len(on)} with the gadget, {len(off)} rho = 0 controls); missing: {', '.join(missing) or 'none'} ==")
say(f"   pre-registration written {rd('prereg_written.txt')}, runs started {rd('runs_started.txt')}")
say(f"   largest |flux balance| {max(abs(r['balance']) for r in R.values()):.1e}; largest solver residual {max(r['resid'] for r in R.values()):.1e}; most iterations {max(r['iters'] for r in R.values())}; solver time {sum(r['seconds'] for r in R.values())/60:.1f} core-minutes")

# W5 controls
worst = 0.0
ncmp = 0
for k, r in off.items():
    s = ref(k)
    if s is None or r['job']['run'] == 'D':          # the stored D runs are at th = 0.1, these at 0.0125: no partner
        continue
    for key in ('sigma_G', 'sigma_H', 'sigma_X'):
        if s[key] > 0:
            worst = max(worst, abs(r[key]/s[key] - 1))
    ncmp += 1
say(f"   W5 new code at rho = 0 against the stored readings ({ncmp} runs with a stored partner, N <= 33124): largest relative difference of sigma_G, sigma_H, sigma_X: {worst:.1e} (<= 1e-5): "
    + chk('W5 rho = 0 regression', worst <= 1e-5) + f";  flux balance <= 1e-9: " + chk('W5 flux balance', max(abs(r['balance']) for r in R.values()) <= 1e-9))
summ['rho0_regression'] = worst

hdr = '      th          u           q           N        w        G/q        G/q(rho=0)  ratio-1    G_tr/q     sigma_Y     Y(rho=0)    sigma_H     H(rho=0)    sigma_X     X(rho=0)    open G/H/X  R0(2N+1)^2'
tables = {}
for run, title, key in (('A', 'A. massless packets (th = 0), q as sim_floor', 'q'), ('V1', 'B. massive, speed scan, th = 0.1', 'u'),
                        ('V2', 'C. massive, speed scan, th = 0.0125', 'u'), ('T1', 'D. massive, mass scan at u = 0.125', 'th')):
    say(f'\n== {title} ==')
    for rule in P.RULES:
        rows = sorted([r for r in on.values() if r['job']['run'] == run and r['rule'] == rule], key=lambda r: -r['job'][key] if run != 'A' else -r['q'])
        say(f'   {rule}')
        say(hdr)
        tab = []
        for r in rows:
            s = ref(r['job']['name'])
            g0 = s['sigma_G']/s['q'] if s else float('nan')
            f = lambda v: f'{v:.3e}' if v == v else '   -     '
            u = r['job']['u'] or 0.0
            say(f"      {r['th']:.4e}  {u:.4e}  {r['q']:.4e}  {r['N']:8d}  {r['w']:.4f}  {r['sigma_G']/r['q']:.5f}    {g0:.5f}     {r['sigma_G']/r['q']/g0 - 1:+.4f}    {r['sigma_G_tr']/r['q']:.4f}     "
                f"{r['sigma_Y']:.3e}   {f(s['sigma_Y'] if s else float('nan'))}   {r['sigma_H']:.3e}   {f(s['sigma_H'] if s else float('nan'))}   {r['sigma_X']:.3e}   {f(s['sigma_X'] if s else float('nan'))}   "
                f"{r['n_open_G']}/{r['n_open_H']}/{r['n_open_X']}       {r['R0']*(2*r['N'] + 1)**2:.4f}")
            tab.append(dict(th=r['th'], u=u, q=r['q'], N=r['N'], w=r['w'], G=r['sigma_G'], G0=(s['sigma_G'] if s else None), Gtr=r['sigma_G_tr'], Y=r['sigma_Y'], Y0=(s['sigma_Y'] if s else None),
                            H=r['sigma_H'], H0=(s['sigma_H'] if s else None), X=r['sigma_X'], X0=(s['sigma_X'] if s else None), oH=r['n_open_H'], oX=r['n_open_X']))
        tables[(run, rule)] = tab
        if run in ('A', 'V1', 'V2'):
            say(f"      log-slope of sigma_G in q over the last 4 points: {slope([t['q'] for t in tab], [t['G'] for t in tab]):+.4f}")
summ['tables'] = {f'{k[0]}_{k[1]}': v for k, v in tables.items()}
say('\n== E. single open channel (N = 256), S-cos-16, th = 0.0125 ==')
for i in range(3):
    r, r0 = on[f'D_u{i}'], off.get(f'D_u{i}')
    say(f"   u {r['job']['u']}: R0 (2N+1)^2 = {r['R0']*(2*r['N'] + 1)**2:.5f} (rho = 0, this code: {r0['R0']*(2*r0['N'] + 1)**2:.5f});  1 - T0 = {1 - r['T0']:.4e} ({1 - r0['T0']:.4e});  sigma_H {r['sigma_H']:.3e} ({r0['sigma_H']:.3e});  sigma_X {r['sigma_X']:.3e} ({r0['sigma_X']:.3e})")

say('\n== registered comparisons ==')
allon = list(on.values())
gap = 0.47
below = [r for r in allon if r['w'] < 0.46]
above = [r for r in allon if r['w'] >= 0.46]
openers = [r for r in allon if r['n_open_H'] + r['n_open_X'] > 0]
say(f"   W2 runs with frequency below 0.46 per tick (doubler gap 0.464 at th = 0.1 .. 0.4745 at th = 0; largest frequency among them {max(r['w'] for r in below):.3f}): {len(below)}; of these with an open H or X/M channel: {sum(1 for r in below if r['n_open_H'] + r['n_open_X'] > 0)}; "
    f"largest sigma_H {max(r['sigma_H'] for r in below):.1e}, largest sigma_X {max(r['sigma_X'] for r in below):.1e}: " + chk('W2 H and X/M closed', all(r['n_open_H'] + r['n_open_X'] == 0 and r['sigma_H'] == 0 and r['sigma_X'] == 0 for r in below)))
say(f"      runs at frequency >= 0.46: {len(above)}; with open doubler channels: " + ('; '.join(f"{r['job']['name']} (th {r['th']}, w {r['w']:.3f}: open H {r['n_open_H']}, X {r['n_open_X']}, sigma_H {r['sigma_H']:.2e}, sigma_X {r['sigma_X']:.2e})" for r in openers) or 'none'))
small = [r for r in allon if r['q'] <= 0.0125 and r['job']['run'] != 'D']
gq = [r['sigma_G']/r['q'] for r in small]
bad = sorted({r['th'] for r in small if abs(r['sigma_G']/r['q']/0.3077 - 1) > 0.05})
say(f"   W3 sigma_G/q, runs with q <= 0.0125: {min(gq):.5f} .. {max(gq):.5f} (within 5 % of 0.3077): " + chk('W3 sigma_G/q = 0.3077', not bad) + (f";  outside for th = {bad}" if bad else ''))
sl = {k: slope([t['q'] for t in tables[k]], [t['G'] for t in tables[k]]) for k in tables if k[0] in ('A', 'V1', 'V2')}
say(f"   W3 slope of sigma_G in u (or q), last 4 points: " + ', '.join(f'{k[0]} {k[1][-2:]}: {v:+.4f}' for k, v in sl.items()) + ' (1 +- 0.05): ' + chk('W3 slope 1', all(abs(v - 1) <= 0.05 for v in sl.values())))
say('   W3 rival (X/M flux returning as a speed-independent floor in the G valley): D = sigma_G(rho) - sigma_G(rho = 0, stored):')
rival = False
for run in ('A', 'V2'):
    for rule in P.RULES:
        tab = [t for t in tables[(run, rule)] if t['G0']]
        say(f"      {run} {rule}: " + '  '.join(f"q {t['q']:.2e}: D {t['G'] - t['G0']:+.2e} (H0 + X0 = {t['H0'] + t['X0']:.2e})" for t in tab[-4:]))
        dl = tab[-1]['G'] - tab[-1]['G0']
        rival |= (run == 'A' and dl > 3e-9)
say(f"      D > 3e-9 at the smallest massless q: {'yes: rival holds' if rival else 'no'}: " + chk('W3 no floor in the G valley', not rival))
yr = [r['sigma_Y']/ref(r['job']['name'])['sigma_Y'] for r in small if ref(r['job']['name']) and ref(r['job']['name'])['sigma_Y'] > 0 and r['w'] < 0.3]
yr_all = [r['sigma_Y']/ref(r['job']['name'])['sigma_Y'] for r in small if ref(r['job']['name']) and ref(r['job']['name'])['sigma_Y'] > 0]
say(f"   W4 sigma_Y / stored rho = 0 value, q <= 0.0125: {min(yr_all):.3f} .. {max(yr_all):.3f} (th <= 0.05 only: {min(yr):.3f} .. {max(yr):.3f}) (within a factor 2): " + chk('W4 Y unchanged', 0.5 <= min(yr_all) and max(yr_all) <= 2))
TDj = json.load(open(os.path.join(HERE, 'results', 'td.json')))
say(f"   W6 time domain: rest state after 50 ticks {TDj['rest']:.1e} (<= 1e-12): " + chk('W6 rest state', TDj['rest'] <= 1e-12) + f";  norm {TDj['norm']:.1e} (<= 1e-12): " + chk('W6 norm', TDj['norm'] <= 1e-12))
for c in TDj['cases']:
    a, b = c['0.0'], c[str(P.RHO)]
    say(f"      {c['rule']}: packet through one seam (th 0.05): probability at |k_x| > pi/4 afterwards {b['inter_td']:.2e} with the gadget, {a['inter_td']:.2e} without (ratio {b['inter_td']/a['inter_td']:.1e}; registered <= 0.1): "
        + chk(f"W6 packet leak {c['rule']}", b['inter_td'] <= 0.1*a['inter_td']) + f";  left the incident channel: time/frequency - 1 = {b['left_td']/b['left_fd'] - 1:+.2%} (rho = 0: {a['left_td']/a['left_fd'] - 1:+.2%}); norm error {b['nerr']:.1e}")
RG = json.load(open(os.path.join(HERE, 'results', 'reg1d.json')))
for c in RG['checks']:
    checks.append((c['label'], c['as_registered']))
say('   W1, W7 (results/reg1d.txt): ' + '; '.join(f"{c['label']}: {'as registered' if c['as_registered'] else 'NOT as registered'}" for c in RG['checks']))

say('\n' + '='*100 + '\nPOST-HOC (not registered)\n' + '='*100)
say('   sigma_G grows with th when the gadget is on: e = sigma_G(rho)/sigma_G(rho = 0) - 1 at u = 0.125 (mass scan), and against the distance to the doubler gap')
for rule in P.RULES:
    tab = [t for t in tables[('T1', rule)] if t['G0'] and t['oH'] == 0]
    say(f"      {rule}: " + '  '.join(f"th {t['th']:.3g}: e {t['G']/t['G0'] - 1:+.4f} (e/th {(t['G']/t['G0'] - 1)/t['th']:.2f})" for t in tab))
    summ[f'e_over_th_{rule}'] = [(t['th'], (t['G']/t['G0'] - 1)/t['th']) for t in tab]
alpha = {rule: summ[f'e_over_th_{rule}'][-1][1] for rule in P.RULES}
for rule in P.RULES:
    v1 = tables[('V1', rule)]; v2 = tables[('V2', rule)]
    say(f"      {rule}: e at th = 0.1 over the speed scan: {v1[0]['G']/v1[0]['G0'] - 1:+.3f} (u 0.5) .. {v1[-1]['G']/v1[-1]['G0'] - 1:+.3f} (u {v1[-1]['u']:.1e});  at th = 0.0125: {v2[0]['G']/v2[0]['G0'] - 1:+.4f} .. {v2[-1]['G']/v2[-1]['G0'] - 1:+.4f}")
say(f"   reading: the excess is elastic same-valley scattering ~ {alpha['S-cos-12']:.1f} th x (q/4 term) at small th (it vanishes with the mass in cell units) and blows up when 4 th nears the doubler gap (th = 0.1: w = 0.40 against 0.46).")
yq = {rule: tables[('T1', rule)][-1]['Y']/tables[('T1', rule)][-1]['q']**3 for rule in P.RULES}
gtr = {rule: tables[('A', rule)][-1]['Gtr']/tables[('A', rule)][-1]['q'] for rule in P.RULES}
say(f"   Y valley at the smallest th: sigma_Y/q^3 = {yq['S-cos-12']:.4f}, {yq['S-cos-16']:.4f} (rho = 0: 0.0477);  massless sigma_G_tr/q at the smallest q: {gtr['S-cos-12']:.4f}, {gtr['S-cos-16']:.4f}")

say('\n' + '='*100 + '\nARITHMETIC ON THE MEASURED LAWS (not measurements; formulas of sim_floor_massive/results/g1.txt)\n' + '='*100)
th_n, u_n = 3.842e-20, 9.933e-5
WAS = {'S-cos-12': ('2.090e-08', '1.3e-17', '6.3e+23'), 'S-cos-16': ('7.870e-09', '1.7e-18', '4.7e+24')}     # copied from sim_floor_massive/results/g1.txt
q_n = 2*th_n*u_n
YEAR = 3.156e7
OmE, VE = 2*math.pi/YEAR, 29.78e3/2.998e8
say(f"   nucleon, Planck cells: th = {th_n:.3e}, Earth orbital speed u = {u_n:.3e}, q = {q_n:.2e};  frequency 4 th = {4*th_n:.1e} per tick against the doubler gap 0.47 per tick")
for rule in P.RULES:
    kap = gtr[rule]*(1 + alpha[rule]*th_n)*q_n + yq[rule]*q_n**3
    da = 6*kap*OmE*VE**2*YEAR
    da_reg = 4*kap*2.662e-6*(1022/2.998e8)**2*YEAR
    say(f"   {rule}: H valleys and X/M: no propagating state below the gap -> sigma_H = sigma_X = 0 for a static mesh (g1.txt: {WAS[rule][1]} and {WAS[rule][0]}); lifetime against conversion into H: not limited by this channel (g1.txt: {WAS[rule][2]} yr; SNO+ 9.0e29 yr)")
    say(f"      kappa_tr(nucleon) = sigma_G_tr + sigma_Y = {kap:.2e} per radian (was {WAS[rule][0]});  Earth heating bound 2.3e-6 / kappa = {2.3e-6/kap:.1e}")
    say(f"      lunar drag, Sun's mesh gradient (g1's post-hoc formula): da/a = 6 kappa Omega_E (V_E/c)^2 = {da:.1e} per yr -> margin {1.5e-14/da:.1e} against 1.5e-14 (was {'1.9' if rule == 'S-cos-12' else '5.1'});  registered form (Moon in the Earth's field, 4 kappa Omega (v/c)^2): {da_reg:.1e} per yr -> margin {1.5e-14/da_reg:.1e}")
    summ[f'nucleon_{rule}'] = dict(kappa=kap, da=da, margin=1.5e-14/da, margin_registered=1.5e-14/da_reg, heating_margin=2.3e-6/kap)
say('   extrapolation: th 16 decades beyond the scans (smallest th 3.9e-4); the th-dependent excess of sigma_G is taken as linear in th (post hoc).')
say('   NOT covered / open: (1) Y = (0, pi) is still an exact same-mass copy (no lazy shift along y: it needs a new seam rule); (2) a mesh that changes in time (cell insertion) can supply the gap energy: not simulated;')
say('   (3) one tick now moves amplitude up to 4 cells along x while c = 2 (results/reg1d.txt); (4) x and y are no longer equivalent: cx/cy - 1 = 0.28 th; (5) one isolated start, 2D, th >= 3.9e-4.')

n_ok = sum(o for _l, o in checks)
say(f"\nw1: {n_ok} of {len(checks)} registered comparisons as registered; not: " + ('; '.join(l for l, o in checks if not o) or 'none'))
summ['checks'] = [dict(label=l, as_registered=o) for l, o in checks]
open(os.path.join(HERE, 'results', 'w1.txt'), 'w').write('\n'.join(out) + '\n')
json.dump(summ, open(os.path.join(HERE, 'results', 'w1.json'), 'w'), indent=1, default=float)
