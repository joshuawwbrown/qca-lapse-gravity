"""Assemble results/m2.txt from results/m2_runs/*.json (registered runs, then the POST-HOC ones) and results/m2_scan/*.json."""
import glob
import json
import math
import os

import numpy as np

import m_mesh as M
import m_thresholds as TH
import m2_posthoc as PH
from m_common import Report

R = Report('m2')
say = R.say
runs = {}
for fn in glob.glob(os.path.join(M.HERE, 'results', 'm2_runs', '*.json')):
    r = json.load(open(fn))
    runs[(r['geo'], round(r['c'], 6), r['q'], r['th'], r['arr'], r['rule'])] = r
get = lambda geo, c, q, th, arr, rule: runs.get((geo, round(c, 6), q, th, arr, rule))


def kap(geo, c, q, th, arr, rule):
    r, ref = get(geo, c, q, th, arr, rule), get(geo, 0.0, q, th, 'golden', 'reflect')
    if r is None or ref is None:
        return None
    return dict(head=r['head'], hc=r['head']/c, lobe=(1 - r['P_main']/ref['P_main'])/abs(r['head']), tr=(r['L_tr'] - ref['L_tr'])/abs(r['head']),
                dL=r['L_tr'] - ref['L_tr'], far=r['in_far'], near=r['in_near'], sector=1 - r['in_far'] - r['in_near'], neg=r['neg_band'], nd=r['nd'], L_ref=ref['L_tr'])


slope = lambda k_hi, k_lo, q_hi, q_lo: math.log(k_hi/k_lo)/math.log(q_hi/q_lo)
C, QS, TM = TH.C_MAIN, TH.Q_MASSLESS, TH.MASSIVE_TH
say(f"== M2 packets across a dislocated sector of the 2D graded mesh: {len(runs)} runs; total stepping + analysis time {sum(r['runtime_s'] for r in runs.values())/60:.1f} core-minutes ==")
say("   kappa = loss per radian of bend = cells of cross-section per column start.  lobe: the scratch's reading; tr: transport (momentum-weighted) reading.")

# ---------------------------------------------------------------- regression and norm
say("\n== regression against the critique scratch (rule reflect, golden, c = 0.1) ==")
worst = [0.0, 0.0]
for (q, th), (h0, k0) in TH.M2_SCRATCH.items():
    k = kap('GEO', C, q, th, 'golden', 'reflect')
    worst = [max(worst[0], abs(k['head'] - h0)), max(worst[1], abs(k['lobe'] - k0))]
    say(f"   q {q} theta {th}: heading {k['head']:+.5f} (scratch {h0:+.5f}), lobe loss / bend {k['lobe']:.3f} (scratch {k0:.3f})")
say(f"   largest differences {worst[0]:.1e}, {worst[1]:.1e} (<= {TH.M2_SCRATCH_TOL}): {R.check('M2 scratch reproduced', worst[0] <= TH.M2_SCRATCH_TOL[0] and worst[1] <= TH.M2_SCRATCH_TOL[1], 'scratch')}")
ne = max(r['norm_err'] for r in runs.values())
say(f"   largest |norm - 1| over all runs {ne:.1e} (<= {TH.M2_NORM}): {R.check('M2 norm', ne <= TH.M2_NORM)}")

# ---------------------------------------------------------------- main table
say(f"\n== massless packets (coin angle 0), c = {C} (47 column starts), golden arrangement, packet sigma 36 ==")
say("   rule     q     heading/c  kappa_lobe  kappa_tr   | not in the far block: back in the near block / still in the sector")
tab = {}
for rule in TH.RULES:
    for q in QS:
        k = kap('GEO', C, q, 0.0, 'golden', rule)
        tab[(rule, q)] = k
        say(f"   {rule:8s} {q:4.2f}   {k['hc']:.4f}     {k['lobe']:6.3f}     {k['tr']:6.3f}    | {k['near']:.4f} / {k['sector']:.4f}")
R.data['massless'] = {f'{r}_{q}': v for (r, q), v in tab.items()}
say("\n   registered comparisons (massless)")
hd = {(r, q): abs(tab[(r, q)]['hc'] - 1) for r in TH.RULES for q in QS}
bad = [f'{r} q {q}: {tab[(r, q)]["hc"]:.3f}' for (r, q), v in hd.items() if v > TH.M2_HEADING]
say(f"   heading = cell count within {TH.M2_HEADING:.0%} for every rule and k: largest misfit {max(hd.values()):.3f}: {R.check('M2 heading = cell count (massless, every rule and k)', not bad)}"
    + (f";  outside: {'; '.join(bad)}" if bad else ''))
hd3 = max(v for (r, q), v in hd.items() if q >= 0.2)
say(f"      at the plan's three k (0.8, 0.4, 0.2): largest misfit {hd3:.4f}.  q = 0.1 has only 0.57 wavelengths per packet sigma; the same q with sigma 72 (below) gives heading/c within 2%.")
lob = {(r, q): tab[(r, q)]['lobe'] for r in TH.RULES for q in QS}
inband = lambda v: TH.CONJ_BAND[0] <= v <= TH.CONJ_BAND[1]
say(f"   critic's conjecture, lobe reading, band {TH.CONJ_BAND}:")
for rule in TH.RULES:
    say(f"      {rule:8s} kappa_lobe = {', '.join(f'{lob[(rule, q)]:.3f}' for q in QS)} over q = {QS};  in the band at q = 0.8, 0.4: {all(inband(lob[(rule, q)]) for q in (0.8, 0.4))}; at all four: {all(inband(lob[(rule, q)]) for q in QS)}")
R.check('M2 critic: every registered rule keeps kappa_lobe within 0.3-2 at the plan\'s three k', all(inband(lob[(r, q)]) for r in TH.RULES for q in (0.8, 0.4, 0.2)), 'critic')
say(f"      conjecture as stated (every rule, q = 0.8, 0.4, 0.2 inside the band): {'holds' if R.checks[-1][1] else 'does NOT hold'}")
ok = all(lob[('T24', q)] <= TH.M2_T24_LOBE_MAX for q in (0.4, 0.8))
say(f"   mine: kappa_lobe(T24) <= {TH.M2_T24_LOBE_MAX} at q = 0.4 and 0.8: {lob[('T24', 0.4)]:.3f}, {lob[('T24', 0.8)]:.3f}: {R.check('M2 T24 leaves the band downwards (lobe)', ok, 'mine')}")
tr = {(r, q): tab[(r, q)]['tr'] for r in TH.RULES for q in QS}
sl = {r: (slope(tr[(r, 0.8)], tr[(r, 0.2)], 0.8, 0.2), slope(tr[(r, 0.4)], tr[(r, 0.1)], 0.4, 0.1)) for r in TH.RULES}
say("   transport reading: log-slope of kappa_tr in q over 0.2 -> 0.8 and over 0.1 -> 0.4:  " + ';  '.join(f'{r}: {sl[r][0]:+.2f}, {sl[r][1]:+.2f}' for r in TH.RULES))
for r in ('reflect', 'Y'):
    say(f"      mine: {r} slope 0.2 -> 0.8 in {TH.M2_TR_EXP_HARD}: {sl[r][0]:+.2f}: {R.check(f'M2 {r}: kappa_tr falls about like q', TH.M2_TR_EXP_HARD[0] <= sl[r][0] <= TH.M2_TR_EXP_HARD[1], 'mine')}")
k2 = [r for r in TH.RULES if sl[r][0] >= TH.M2_K2_FALL and sl[r][1] >= TH.M2_K2_FALL]
say(f"      rules that fall like k^2 (both slopes >= {TH.M2_K2_FALL}): {k2 or 'none'} (mine: none): {R.check('M2 no registered rule falls like k^2', not k2, 'mine')}")
ab = lambda q: 2*math.sin(q/2)**2/q
fl = {(r, q): tr[(r, q)]/ab(q) for r in ('reflect', 'Y') for q in (0.2, 0.4, 0.8)}
say(f"      kappa_tr / [2 sin^2(q/2)/q] (phase-step floor) at q = 0.2, 0.4, 0.8:  reflect {', '.join(f'{fl[('reflect', q)]:.2f}' for q in (0.2, 0.4, 0.8))};  Y {', '.join(f'{fl[('Y', q)]:.2f}' for q in (0.2, 0.4, 0.8))}  "
    f"(mine: all >= {TH.M2_AB_FLOOR}): {R.check('M2 phase-step floor holds for reflect and Y', min(fl.values()) >= TH.M2_AB_FLOOR, 'mine')}")
cf = {(r, q): tr[(r, q)]/q for r in ('reflect', 'Y') for q in (0.2, 0.4, 0.8)}
say(f"      kappa_tr / q:  reflect {', '.join(f'{cf[('reflect', q)]:.2f}' for q in (0.2, 0.4, 0.8))};  Y {', '.join(f'{cf[('Y', q)]:.2f}' for q in (0.2, 0.4, 0.8))}  (mine: all in {TH.M2_TR_COEFF}): "
    f"{R.check('M2 kappa_tr / q of order one for reflect and Y', all(TH.M2_TR_COEFF[0] <= v <= TH.M2_TR_COEFF[1] for v in cf.values()), 'mine')}")
g = [tr[('T24', q)]/tr[('reflect', q)] for q in (0.4, 0.8)]
say(f"   mine: kappa_tr(T24) / kappa_tr(reflect) at q = 0.4, 0.8: {g[0]:.2f}, {g[1]:.2f} (<= {TH.M2_T24_GAIN}): {R.check('M2 T24 at most half of reflect (transport)', max(g) <= TH.M2_T24_GAIN, 'mine')};  "
    f"T24 flatter than reflect (slope {sl['T24'][0]:+.2f} < {sl['reflect'][0]:+.2f}): {R.check('M2 T24 flatter than reflect', sl['T24'][0] < sl['reflect'][0], 'mine')};  "
    f"T24 <= T8 at q = 0.4, 0.8: {R.check('M2 T24 <= T8', all(tr[('T24', q)] <= tr[('T8', q)] for q in (0.4, 0.8)), 'mine')}")
best = min(tr.values())
say(f"   requirement kappa < {TH.M2_REQUIREMENT:g}: smallest registered kappa_tr at any simulated k = {best:.3f} ({min(tr, key=tr.get)}): requirement met at simulated k: {best < TH.M2_REQUIREMENT} "
    f"(registered: not met): {R.check('M2 requirement not met at simulated k (expected failure)', (best < TH.M2_REQUIREMENT) == TH.M2_REQUIREMENT_MET_AT_SIM_K, 'mine')}")

# ---------------------------------------------------------------- single dislocation
say("\n== one column start in mid-beam (c = 1/240): sigma_tr = (L - L_ref) sqrt(2 pi) sigma, cells ==")
sg = {}
for rule in ('reflect', 'T24'):
    for q in (0.8, 0.4, 0.2):
        k = kap('GEO', 1.0/240, q, 0.0, 'wall', rule)
        sg[(rule, q)] = k['dL']*math.sqrt(2*math.pi)*TH.GEO['sig']
    say(f"   {rule:8s} sigma_tr = {', '.join(f'{sg[(rule, q)]:.3f}' for q in (0.8, 0.4, 0.2))} at q = 0.8, 0.4, 0.2;  / phase-step value 2 sin^2(q/2)/q: {', '.join(f'{sg[(rule, q)]/ab(q):.2f}' for q in (0.8, 0.4, 0.2))}")
rr = [sg[('reflect', q)]/ab(q) for q in (0.8, 0.4, 0.2)]
say(f"   mine: reflect / phase-step value in {TH.M2_SINGLE_REFLECT}: {R.check('M2 single start: reflect = phase step + a core of the same order', all(TH.M2_SINGLE_REFLECT[0] <= v <= TH.M2_SINGLE_REFLECT[1] for v in rr), 'mine')};  "
    f"T24 / reflect at q = 0.4, 0.8: {sg[('T24', 0.4)]/sg[('reflect', 0.4)]:.2f}, {sg[('T24', 0.8)]/sg[('reflect', 0.8)]:.2f} (<= {TH.M2_SINGLE_T24}): "
    f"{R.check('M2 single start: T24 well below reflect', max(sg[('T24', q)]/sg[('reflect', q)] for q in (0.4, 0.8)) <= TH.M2_SINGLE_T24, 'mine')}")
R.data['single'] = {f'{r}_{q}': v for (r, q), v in sg.items()}

# ---------------------------------------------------------------- massive
say(f"\n== massive packets (coin angle {TM}; v = 0.45 c at q = 0.23), c = {C}, golden ==")
say("   rule     q      v(cells/tick)  heading/c  kappa_lobe  kappa_tr")
mt = {}
for rule in TH.RULES:
    for q in TH.Q_MASSIVE:
        k = kap('GEO', C, q, TM, 'golden', rule)
        mt[(rule, q)] = k
        say(f"   {rule:8s} {q:5.3f}  {get('GEO', C, q, TM, 'golden', rule)['vx']:.3f}          {k['hc']:.4f}     {k['lobe']:6.3f}     {k['tr']:6.3f}")
R.data['massive'] = {f'{r}_{q}': v for (r, q), v in mt.items()}
bad = [f'{r} q {q}: {mt[(r, q)]["hc"]:.3f}' for r in TH.RULES for q in TH.Q_MASSIVE if abs(mt[(r, q)]['hc'] - 1) > TH.M2_HEADING]
say(f"   heading = cell count within {TH.M2_HEADING:.0%}: {R.check('M2 heading = cell count (massive, every rule and k)', not bad)}" + (f";  outside: {'; '.join(bad)}  (q = 0.115: 0.66 wavelengths per sigma; the undislocated run already has L_ref = {mt[('reflect', 0.115)]['L_ref']:.4f})" if bad else ''))
ms = slope(mt[('reflect', 0.46)]['tr'], mt[('reflect', 0.115)]['tr'], 0.46, 0.115)
say(f"   mine: reflect log-slope of kappa_tr over q = 0.115 -> 0.46: {ms:+.2f} (>= {TH.M2_MASSIVE_FALL}): {R.check('M2 massive: reflect falls with k', ms >= TH.M2_MASSIVE_FALL, 'mine')};  "
    f"T24 <= reflect at q = 0.46, 0.23: {mt[('T24', 0.46)]['tr']:.3f} vs {mt[('reflect', 0.46)]['tr']:.3f}, {mt[('T24', 0.23)]['tr']:.3f} vs {mt[('reflect', 0.23)]['tr']:.3f}: "
    f"{R.check('M2 massive: T24 <= reflect', all(mt[('T24', q)]['tr'] <= TH.M2_MASSIVE_T24*mt[('reflect', q)]['tr'] for q in (0.46, 0.23)), 'mine')}")
say("\n== rest state (uniform positive-energy state at coin angle 0.2 on a small mesh with 3 column starts): residual after one tick ==")
rs = {r: M.rest_residual(r)[0] for r in TH.RULES}
say("   " + ';  '.join(f'{r}: {v:.1e}' for r, v in rs.items()))
say(f"   mine: reflect, T8, T24 exact (<= {TH.M2_REST_EXACT}): {R.check('M2 rest state exact for reflect and T', max(rs[r] for r in ('reflect', 'T8', 'T24')) <= TH.M2_REST_EXACT, 'mine')};  "
    f"Y not (>= {TH.M2_REST_Y_MIN}): {R.check('M2 rest state not exact for Y', rs['Y'] >= TH.M2_REST_Y_MIN, 'mine')}")

# ---------------------------------------------------------------- robustness
say("\n== robustness (registered as checks, not pass/fail) ==")
for rule in ('reflect', 'T24'):
    a, b, d = kap('GEO', C, 0.4, 0.0, 'golden', rule), kap('GEO', C, 0.4, 0.0, 'random', rule), kap('GEO', TH.C_DILUTE, 0.4, 0.0, 'golden', rule)
    f1, f2 = max(a['tr'], b['tr'])/min(a['tr'], b['tr']), max(a['tr'], d['tr'])/min(a['tr'], d['tr'])
    say(f"   {rule:8s} q 0.4: kappa_tr golden {a['tr']:.3f}, random {b['tr']:.3f} (heading/c {b['hc']:.3f}), dilute c = {TH.C_DILUTE} {d['tr']:.3f} (heading/c {d['hc']:.3f}); "
        f"factors {f1:.2f}, {f2:.2f} (< {TH.M2_ROBUST}): {R.check(f'M2 robust to arrangement and density, {rule}', max(f1, f2) < TH.M2_ROBUST, 'mine')}")
    say(f"            dilute, q = 0.2, 0.1: kappa_tr {kap('GEO', TH.C_DILUTE, 0.2, 0.0, 'golden', rule)['tr']:.3f}, {kap('GEO', TH.C_DILUTE, 0.1, 0.0, 'golden', rule)['tr']:.3f}")
say(f"   everything x 2 (sigma 72, mesh 2600 x 960, c = {TH.C_BIG}, 48 starts):")
for q, rule in ((0.2, 'reflect'), (0.1, 'reflect'), (0.1, 'T24')):
    k = kap('GEO2', TH.C_BIG, q, 0.0, 'golden', rule)
    say(f"      {rule:8s} q {q}: heading/c {k['hc']:.4f}, kappa_lobe {k['lobe']:.3f}, kappa_tr {k['tr']:.3f}   (sigma 36: {tr[(rule, q)]:.3f})")

# ---------------------------------------------------------------- heating arithmetic
E = TH.EARTH
coef = E['M']*E['v']**2*E['Omega']*(E['v']/E['c'])**2
say("\n== heating arithmetic (plan: 1.0e19 x kappa W against ~47 TW) ==")
say(f"   M v^2 x Omega x (v/c)^2 for the Earth = {coef:.3e} W per unit kappa (the plan's 1.0e19).  With f^-2 cells per axis the cell gradient is 2 g/c^2, which doubles it: {2*coef:.2e} W.")
say(f"   {E['heat_TW']:g} TW / {coef:.2e} W = {E['heat_TW']*1e12/coef:.1e}  (the plan's ~5e-6);  with the factor 2: {E['heat_TW']*1e12/(2*coef):.1e}.")

# ---------------------------------------------------------------- POST-HOC
say("\n" + "="*100)
say("POST-HOC (designed after the registered runs above were seen; nothing below was registered)")
say("="*100)
say("Why: 'reflect' stays near 1.2-1.4 down to q = 0.1 while 'Y' falls (1.06, 0.31, 0.13) and my registered rule T does not beat Y at long waves.")
say("Reading: the walk has eight Dirac valleys (two x, two y substeps per tick).  A column start shifts the mesh by one cell = a phase K_x")
say("for a valley at wavevector K: flux 1/2 for the K_x = pi valleys, 1/4 for K_x = +-pi/2, 0 for K_x = 0.  A start rule that is sharp on the")
say("cell scale converts long waves into those valleys.  Rule 'W<M>' (wide splice) re-divides M columns into M + 1 at the starting row with a")
say("smooth isometry (not a unit-hop rule: see the sideways shares below); 'W<M>r' adds the rotation that keeps the rest state exact.")
say("\n== core scan: one column start, wave running along the columns (no phase step), sigma_y = 3/q, mesh at least 4 wavelengths wide ==")
scan = {}
for fn in glob.glob(os.path.join(M.HERE, 'results', 'm2_scan', '*.json')):
    r = json.load(open(fn))
    scan[(r['rule'], r['q'])] = r
qs = sorted(PH.SCAN_Q, reverse=True)
say("   rule      sigma_tot (cells) at q = " + ', '.join(f'{q:g}' for q in qs) + "    | log-slope of the last halving | share of the scattered part outside the Gamma valley (lowest q)")
for rule in PH.SCAN_RULES:
    v = [scan[(rule, q)]['sigma_tot'] for q in qs]
    say(f"   {rule:8s}  {', '.join(f'{x:.4f}' for x in v)}   | {slope(v[-2], v[-1], qs[-2], qs[-1]):+.2f} | {scan[(rule, qs[-1])]['out_of_valley']:.3f}")
say("   transport-weighted sigma_tr:  " + ';  '.join(f"{rule}: {', '.join(f'{scan[(rule, q)]['sigma_tr']:.4f}' for q in qs)}" for rule in PH.SCAN_RULES))
yv = [scan[('Y', q)]['sigma_tot']*scan[('Y', q)]['out_of_valley'] for q in qs]
say(f"   Y, part outside the Gamma valley: {', '.join(f'{x:.4f}' for x in yv)};  log-slopes per halving {', '.join(f'{slope(yv[i], yv[i + 1], qs[i], qs[i + 1]):+.2f}' for i in range(len(qs) - 1))}  (flux-1/4 valleys would give +0.5)")
wv = [scan[('W16', q)]['sigma_tot']*scan[('W16', q)]['out_of_valley'] for q in qs]
say(f"   W16, part outside the Gamma valley: {', '.join(f'{x:.2e}' for x in wv)}")
say(f"   largest |norm - 1| {max(r['norm_err'] for r in scan.values()):.1e};  scan time {sum(r['runtime_s'] for r in scan.values())/60:.1f} core-minutes")
R.data['scan'] = {f'{r}_{q}': v for (r, q), v in scan.items()}

say(f"\n== sector runs, massless, c = {C}, golden (same readings as the registered table) ==")
say("   rule     q     heading/c  kappa_lobe  kappa_tr")
pt = {}
for rule in ('W8', 'W16', 'W16r', 'W32r', 'T96'):
    for q in QS:
        k = kap('GEO', C, q, 0.0, 'golden', rule)
        if k is None:
            continue
        pt[(rule, q)] = k
        say(f"   {rule:8s} {q:4.2f}   {k['hc']:.4f}     {k['lobe']:6.3f}     {k['tr']:6.3f}")
for rule in ('W8', 'W16', 'W16r', 'W32r'):
    if all((rule, q) in pt for q in QS):
        say(f"   {rule}: log-slope of kappa_tr over 0.2 -> 0.8: {slope(pt[(rule, 0.8)]['tr'], pt[(rule, 0.2)]['tr'], 0.8, 0.2):+.2f}, over 0.1 -> 0.4: {slope(pt[(rule, 0.4)]['tr'], pt[(rule, 0.1)]['tr'], 0.4, 0.1):+.2f};  "
            f"kappa_tr / q = {', '.join(f'{pt[(rule, q)]['tr']/q:.3f}' for q in QS)};  kappa_tr / reflect = {', '.join(f'{pt[(rule, q)]['tr']/tr[('reflect', q)]:.3f}' for q in QS)}")
if ('T96', 0.4) in pt:
    say(f"   taper length: kappa_tr at q = 0.4: T8 {tr[('T8', 0.4)]:.3f}, T24 {tr[('T24', 0.4)]:.3f}, T96 {pt[('T96', 0.4)]['tr']:.3f};  at q = 0.8: {tr[('T8', 0.8)]:.3f}, {tr[('T24', 0.8)]:.3f}, {pt[('T96', 0.8)]['tr']:.3f}")
say(f"   everything x 2 (sigma 72, c = {TH.C_BIG}):")
for q, rule in ((0.2, 'Y'), (0.1, 'Y'), (0.1, 'W16r')):
    k = kap('GEO2', TH.C_BIG, q, 0.0, 'golden', rule)
    if k:
        pt[('big', rule, q)] = k
        say(f"      {rule:8s} q {q}: heading/c {k['hc']:.4f}, kappa_lobe {k['lobe']:.3f}, kappa_tr {k['tr']:.3f}")
say(f"\n== sector runs, massive (coin angle {TM}), c = {C} ==")
for rule in ('W16', 'W16r'):
    for q in (0.46, 0.23):
        k = kap('GEO', C, q, TM, 'golden', rule)
        if k:
            pt[('m', rule, q)] = k
            say(f"   {rule:8s} q {q}: heading/c {k['hc']:.4f}, kappa_lobe {k['lobe']:.3f}, kappa_tr {k['tr']:.3f}   (reflect {mt[('reflect', q)]['tr']:.3f}, Y {mt[('Y', q)]['tr']:.3f})")
R.data['posthoc'] = {'_'.join(str(x) for x in k): v for k, v in pt.items()}
rsw = {r: M.rest_residual(r)[0] for r in ('W8', 'W16', 'W16r', 'W32r')}
say("   rest-state residual: " + ';  '.join(f'{r}: {v:.1e}' for r, v in rsw.items()))
# how far from a unit-hop rule is W?
import scipy.linalg as sl
for Mw in (8, 16, 32):
    i = np.arange(Mw + 1)
    u = i/Mw
    x = i - (u - np.sin(2*np.pi*u)/(2*np.pi))
    A = np.maximum(0.0, 1 - np.abs(x[:, None] - np.arange(Mw)[None, :]))
    V = A @ sl.fractional_matrix_power(A.T @ A, -0.5).real
    far = [1 - V[j, j]**2 - V[j + 1, j]**2 for j in range(Mw)]
    say(f"   W{Mw}: share of an up-mover's probability sent to a child that is not one of its two nearest: largest {max(far):.2e}, mean {np.mean(far):.2e} (zero would be a unit-hop rule)")

say("\n== what the post-hoc runs say (written after them) ==")
ref_s, w_s, wr_s = (scan[(r, qs[-1])]['sigma_tot'] for r in ('reflect', 'W16', 'W16r'))
say(f"   reflect: sigma_tot -> {ref_s:.3f} cell at q = {qs[-1]} and {scan[('reflect', qs[-1])]['out_of_valley']:.1%} of it leaves the Gamma valley: the conjecture holds for the sharp rule, and its mechanism is valley conversion.")
say(f"   W16 / W16r: sigma_tot = {w_s:.4f} / {wr_s:.4f} cell at q = {qs[-1]}, halving with q (last slopes {slope(scan[('W16', qs[-2])]['sigma_tot'], w_s, qs[-2], qs[-1]):+.2f} / "
    f"{slope(scan[('W16r', qs[-2])]['sigma_tot'], wr_s, qs[-2], qs[-1]):+.2f}): {ref_s/w_s:.0f}x / {ref_s/wr_s:.0f}x below reflect and still falling like q^1.")
sec = [(0.4, pt[('W16r', 0.4)]['tr']), (0.2, pt[('W16r', 0.2)]['tr']), (0.1, pt[('big', 'W16r', 0.1)]['tr'])]
ssl = [slope(sec[i][1], sec[i + 1][1], sec[i][0], sec[i + 1][0]) for i in range(2)]
say(f"   Sector runs (wave across the columns), W16r: kappa_tr = {', '.join(f'{v:.3f} at q {q}' for q, v in sec)} (the last with sigma 72): log-slopes {ssl[0]:+.2f}, {ssl[1]:+.2f}: it falls,")
say("   but about like sqrt(q), not like q; my hand estimate of a phase-step floor 2 sin^2(q/2)/q is not confirmed either (W16r is at "
    f"{sec[0][1]/ab(0.4):.2f}, {sec[1][1]/ab(0.2):.2f}, {sec[2][1]/ab(0.1):.2f} of it).")
A_q, B_q = scan[('W16r', qs[-1])]['sigma_tr']/qs[-1], sec[-1][1]/math.sqrt(sec[-1][0])
say(f"   Extrapolations (not measurements): kappa = {A_q:.2f} q (scan) reaches {TH.M2_REQUIREMENT:g} at q = {TH.M2_REQUIREMENT/A_q:.0e};  kappa = {B_q:.3f} sqrt(q) (sector) at q = {(TH.M2_REQUIREMENT/B_q)**2:.0e}.")
say("   Either needs the measured law to hold for 3 to 7 more decades of q, and the cell to be that much smaller than every wavelength that matters.")
say(f"   Smallest kappa_tr actually measured in a sector run: {min(v['tr'] for k, v in pt.items() if k[0] in ('W8', 'W16', 'W16r', 'W32r')):.4f}; smallest sigma_tot in the scan: {min(r['sigma_tot'] for r in scan.values()):.4f} cell.  Neither is below {TH.M2_REQUIREMENT:g}.")
say("   Caveats: W is not a unit-hop rule; Y and W8/W16 do not keep the rest state (W..r and reflect/T do); slow massive packets below q = 0.115 were not run;")
say("   the massive q = 0.115 headings (0.76-0.77 of the cell count) were not rechecked with a wider packet.")
R.close()
