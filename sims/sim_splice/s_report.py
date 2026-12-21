"""Assembles results/s1.txt / s1.json from the run files: registered comparisons first, then the extrapolation (marked: written after)."""
import glob
import json
import math
import os

import numpy as np

import s_lib as S
import s_prereg as PR
from s_common import Report
from s_runs import scan_key, sector_key, OUT_SCAN, OUT_SEC

R = Report('s1')
say, chk = R.say, R.check
ALG = json.load(open(os.path.join(S.HERE, 'results', 'prereg_algebra.json')))
OLD = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_tenflow/results')


def scan(rule, q, th=0.0):
    fn = os.path.join(OUT_SCAN, scan_key(rule, q, th) + '.json')
    return json.load(open(fn)) if os.path.exists(fn) else None


def sector(geo, c, q, th, rule):
    fn = os.path.join(OUT_SEC, sector_key(geo, c, q, th, rule) + '.json')
    return json.load(open(fn)) if os.path.exists(fn) else None


def kap(geo, c, q, th, rule):
    r, ref = sector(geo, c, q, th, rule), sector('A' if geo == 'OLD' else geo, 0.0, q, th, 'reflect')
    b = abs(r['head'])
    return dict(tr=(r['L_tr'] - ref['L_tr'])/b, inter=(r['P_out'] - ref['P_out'])/b, intra=(r['L_intra'] - ref['L_intra'])/b,
                sector=(r['P_sector'] - ref['P_sector'])/b, taper=(r['P_taper'] - ref['P_taper'])/b, head=r['head']/r['c'],
                lobe=(ref['P_main'] - r['P_main'])/b, inter_floor=ref['P_out']/b)


def slope(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def within(vals, f):
    g = math.exp(np.mean(np.log(vals)))
    return all(g/f <= v <= g*f for v in vals), g, max(max(vals)/g, g/min(vals))


nscan, nsec = len(glob.glob(os.path.join(OUT_SCAN, '*.json'))), len(glob.glob(os.path.join(OUT_SEC, '*.json')))
allruns = [json.load(open(f)) for f in glob.glob(os.path.join(OUT_SCAN, '*.json')) + glob.glob(os.path.join(OUT_SEC, '*.json'))]
core_min = sum(r['runtime_s'] for r in allruns)/60
say(f"== S1 splice smoothness: {nscan} core scans (of {len(PR.scan_jobs())} registered) and {nsec} sector runs (of {len(PR.sector_jobs())}); stepping + analysis {core_min:.1f} core-minutes ==")
say(f"   pre-registration written {open(os.path.join(S.HERE, 'results', 'prereg_written.txt')).read().strip()}, runs started {open(os.path.join(S.HERE, 'results', 'runs_started.txt')).read().strip()}")
say(f"   largest |norm - 1| over all runs {max(r['norm_err'] for r in allruns):.1e}")
R.data['core_minutes'], R.data['norm_err'] = core_min, max(r['norm_err'] for r in allruns)

# ---------------------------------------------------------------------------- 0 regression
say("\n== 0. code regression against sim_tenflow (old rules, old readings) ==")
ok = True
for rule, q in (('reflect', 0.4), ('reflect', 0.025), ('W16r', 0.4), ('W16r', 0.1), ('W16r', 0.025)):
    n, o = scan(rule, q), json.load(open(f'{OLD}/m2_scan/{rule}_q{q:g}.json'))
    d = abs(n['sigma_tot'] - o['sigma_tot'])
    ok &= d < 1e-9
    say(f"   core scan {rule:8s} q {q:5.3f}: sigma_tot {n['sigma_tot']:.6f} (stored {o['sigma_tot']:.6f})")
n, o = sector('OLD', PR.C_A, 0.4, 0.0, 'W16r'), json.load(open(f'{OLD}/m2_runs/GEO_c0.1_q0.4_th0_golden_W16r.json'))
k_old = kap('OLD', PR.C_A, 0.4, 0.0, 'W16r')
ok &= abs(n['L_tr'] - o['L_tr']) < 1e-9 and abs(n['head'] - o['head']) < 1e-9
say(f"   sector W16r, old core positions, q 0.4: heading {n['head']:.6f} (stored {o['head']:.6f}), L_tr {n['L_tr']:.6f} (stored {o['L_tr']:.6f}), kappa_tr {k_old['tr']:.4f} (sim_tenflow 0.046)")
say(f"   identical to the stored numbers: {chk('S0 regression against sim_tenflow', ok, 'mine')}")

# ---------------------------------------------------------------------------- 1 rest state and locality
say("\n== 1. rest state and locality of the rules ==")
say("   share of an input slot's probability that lands more than d cells away (parent coordinates); mean over the block's input slots / worst slot")
say("   rule          rest residual  |  d > 1          d > 2          d > 4          d > 8          | reach: cells beyond which every slot sends < 1e-6")
rest = {}
for r in ['reflect', 'W16r'] + PR.S_ALL:
    rest[r] = S.rest_residual(r)[0]
    if r == 'reflect':
        say(f"   {r:12s}  {rest[r]:.1e}        |  unit hops only")
        continue
    a = ALG[r]
    say(f"   {r:12s}  {rest[r]:.1e}        |  " + '  '.join(f"{a['hop'][d][0]:.1e}/{a['hop'][d][1]:.1e}" for d in ('1', '2', '4', '8')) + f"  | {a['reach']}")
R.data['rest'], R.data['hop'] = rest, {r: ALG[r]['hop'] for r in ALG}
R.data['reach'] = {r: ALG[r]['reach'] for r in ALG}
worst_rest = max(rest[r] for r in PR.S_ALL)
say(f"   H6 rest state exact for every S rule: largest residual {worst_rest:.1e} (<= {PR.H6_REST:g}): {chk('H6 rest state exact', worst_rest <= PR.H6_REST, 'mine')}")
m1 = [ALG[f'S-{p}-{L}']['hop']['1'][0] for p in S.PROFILES for L in PR.LS]
w1 = [ALG[f'S-{p}-{L}']['hop']['1'][1] for p in S.PROFILES for L in PR.LS]
say(f"   share moving more than one cell: mean {min(m1):.3f} .. {max(m1):.3f}, worst slot {min(w1):.3f} .. {max(w1):.3f}; it does not shrink with L.")
for p in S.PROFILES:
    rc = [ALG[f'S-{p}-{L}']['reach'] for L in PR.LS]
    say(f"   reach of {p:5s} at L = 4 .. 128: {rc}; log-slope in L over 16 .. 128: {slope(PR.LS[2:], rc[2:]):+.2f}  (sqrt(L) would be +0.5)")
say("   (sim_tenflow's 1.6 % for the 16-column splice was the mean share sent to a child that is not one of the two nearest; the same matrix here: "
    f"mean {ALG['W16r']['hop']['1'][0]:.3f}, worst slot {ALG['W16r']['hop']['1'][1]:.3f} beyond one cell, counting all four blocks of the rule.)")

# ---------------------------------------------------------------------------- 2 core scan: inter-valley
say("\n== 2. core scan (one start, wave along the columns): inter-valley cross-section sigma_inter, cells per start ==")
QS = list(PR.SCAN_Q) + [0.025, 0.0125]
say("   rule          D (algebra)  | sigma_inter at q = " + ', '.join(f'{q:g}' for q in QS) + "   | sigma_inter / D at q = 0.05")
SI = {}
for r in PR.SCAN_RULES:
    row = []
    for q in QS:
        s = scan(r, q)
        SI[(r, q)] = s['sigma_inter_x'] if s else None
        row.append(f"{s['sigma_inter_x']:.2e}" if s else '   -    ')
    D = ALG[r]['D0'] if r in ALG else float('nan')
    say(f"   {r:12s}  {D:.2e}     | " + '  '.join(row) + (f"   | {SI[(r, 0.05)]/D:.3f}" if r in ALG else ''))
R.data['sigma_inter'] = {f'{r}_{q:g}': v for (r, q), v in SI.items() if v is not None}
for qf in (0.4, 0.1, 0.05):
    use = [r for r in PR.S_ALL if SI[(r, qf)] > PR.SCAN_FLOOR]
    ratios = [SI[(r, qf)]/ALG[r]['D0'] for r in use]
    okf, g, spread = within(ratios, PR.H1_RATIO)
    R.data[f'H1_spread_q{qf:g}'] = spread
    txt = f"   H1 at q = {qf:g}: sigma_inter / D over {len(use)} S rules above {PR.SCAN_FLOOR:g}: geometric mean {g:.3f}, min {min(ratios):.3f}, max {max(ratios):.3f} (largest factor from the mean {spread:.2f})"
    say(txt + (f": {chk('H1 sigma_inter / D constant within a factor 3 (q = 0.05)', okf, 'caller')}" if qf == 0.05 else ''))
    R.data[f'H1_ratio_q{qf:g}'] = dict(rules=use, ratios=ratios, gmean=g)
    for p in S.PROFILES:
        rr = [SI[(f'S-{p}-{L}', qf)]/ALG[f'S-{p}-{L}']['D0'] for L in PR.LS if SI[(f'S-{p}-{L}', qf)] > PR.SCAN_FLOOR]
        say(f"        {p:5s}: sigma_inter / D at L = 4 .. : " + ', '.join(f'{v:.3f}' for v in rr))
qf = 0.05
sl = slope(PR.LS, [SI[(f'S-lin-{L}', qf)] for L in PR.LS])
say(f"   lin: log-slope of sigma_inter in L (4 .. 128, q = 0.05) {sl:+.2f}  (registered {PR.H1_SLOPE_LIN}; D itself: {slope(PR.LS, [ALG[f'S-lin-{L}']['D0'] for L in PR.LS]):+.2f}): "
    f"{chk('H1 lin: power law, slope -1.5 .. -2.5', PR.H1_SLOPE_LIN[0] <= sl <= PR.H1_SLOPE_LIN[1], 'caller')}")
Lc = [L for L in (8, 16, 32, 64, 128) if SI[(f'S-cos-{L}', qf)] > PR.SCAN_FLOOR]
sc = slope(Lc, [SI[(f'S-cos-{L}', qf)] for L in Lc])
say(f"   cos: log-slope of sigma_inter in L ({Lc[0]} .. {Lc[-1]}, q = 0.05) {sc:+.2f}  (registered {PR.H1_SLOPE_COS}; D itself: {slope(Lc, [ALG[f'S-cos-{L}']['D0'] for L in Lc]):+.2f}): "
    f"{chk('H1 cos: steeper power law, slope -5 .. -8', PR.H1_SLOPE_COS[0] <= sc <= PR.H1_SLOPE_COS[1], 'caller')}")
gd = SI[('S-gauss-32', qf)]/SI[('S-gauss-16', qf)]
say(f"   gauss: sigma_inter(32) / sigma_inter(16) at q = 0.05: {gd:.2e}  (registered < {PR.H1_GAUSS_DROP:g}; D ratio {ALG['S-gauss-32']['D0']/ALG['S-gauss-16']['D0']:.1e}): "
    f"{chk('H1 gauss: faster than a power law (32 vs 16 below 1e-3)', gd < PR.H1_GAUSS_DROP, 'caller')}")
say("        gauss, sigma_inter at L = 8, 12, 16, 20, 24, 32, 64, 128 (q = 0.05): " + ', '.join(f"{SI[(f'S-gauss-{L}', qf)]:.2e}" for L in (8, 12, 16, 20, 24, 32, 64, 128)))
R.data['slopes_L'] = dict(lin=sl, cos=sc, gauss_32_16=gd)
# H2: q-dependence
say("   q-dependence (H2): log-slope of sigma_inter from q = 0.1 to the lowest q run, rules above the floor at both ends")
h2 = {}
for r in PR.SCAN_RULES:
    ql = min(q for q in QS if SI[(r, q)] is not None)
    if SI[(r, ql)] > PR.SCAN_FLOOR and SI[(r, 0.1)] > PR.SCAN_FLOOR:
        h2[r] = (ql, slope([ql, 0.1], [SI[(r, ql)], SI[(r, 0.1)]]), slope([ql, 2*ql], [SI[(r, ql)], SI[(r, 2*ql)]]))
say("        " + ';  '.join(f"{r} {v[1]:+.2f} (to {v[0]:g}; last halving {v[2]:+.2f})" for r, v in h2.items()))
s_h2 = [v[1] for r, v in h2.items() if r.startswith('S-')]
n_in = sum(PR.H2_SLOPE[0] <= v <= PR.H2_SLOPE[1] for v in s_h2)
n_flat = sum(v < PR.H2_RIVAL for v in s_h2)
say(f"   S rules: {n_in} of {len(s_h2)} slopes inside {PR.H2_SLOPE}; {n_flat} below {PR.H2_RIVAL} (a q-independent floor); median {np.median(s_h2):+.2f}, range {min(s_h2):+.2f} .. {max(s_h2):+.2f}: "
    f"{chk('H2 sigma_inter falls like q for every S rule (slope 0.7 .. 1.5)', n_in == len(s_h2), 'mine')}")
rs = h2['reflect'][1]
say(f"   reflect: slope {rs:+.3f} (registered: stays at 1 cell): {chk('H2 reflect stays at one cell', abs(rs) < 0.1 and SI[('reflect', 0.025)] > 0.7, 'mine')}")
R.data['H2'] = {r: dict(q_low=v[0], slope=v[1], last=v[2]) for r, v in h2.items()}

# ---------------------------------------------------------------------------- 3 core scan: intra-valley
say("\n== 3. core scan: intra-valley cross-section (Gamma box, tapered 2D reading), cells per start ==")
say("   rule          S1 (algebra) | sigma_gamma at q = " + ', '.join(f'{q:g}' for q in QS) + "   | transport-weighted at the lowest q | sigma_tot at q = 0.4")
SG, ST = {}, {}
for r in PR.SCAN_RULES:
    row, last = [], None
    for q in QS:
        s = scan(r, q)
        SG[(r, q)] = s['sigma_gamma'] if s else None
        ST[(r, q)] = s['sigma_tot'] if s else None
        row.append(f"{s['sigma_gamma']:.2e}" if s else '   -    ')
        last = s or last
    say(f"   {r:12s}  " + (f"{ALG[r]['S1']:.2e}" if r in ALG else '   -    ') + "     | " + '  '.join(row) + f"   | {last['sigma_gamma_tr']:.2e} | {ST[(r, 0.4)]:.2e}")
R.data['sigma_gamma'] = {f'{r}_{q:g}': v for (r, q), v in SG.items() if v is not None}
R.data['sigma_tot'] = {f'{r}_{q:g}': v for (r, q), v in ST.items() if v is not None}
small = ['S-lin-8', 'S-cos-8', 'S-cos-16', 'S-gauss-16']
sl3 = {r: slope([0.025, 0.05], [SG[(r, 0.025)], SG[(r, 0.05)]]) for r in small}
pre = [SG[(r, 0.025)] for r in small]
say(f"   H3 point-like regime (q L <= 0.4): log-slope of sigma_gamma between q = 0.05 and 0.025: " + ', '.join(f'{r} {v:+.2f}' for r, v in sl3.items())
    + f"  (registered {PR.H3_SLOPE}): {chk('H3 sigma_gamma falls like q for q L <= 0.4', all(PR.H3_SLOPE[0] <= v <= PR.H3_SLOPE[1] for v in sl3.values()), 'mine')}")
say(f"      sigma_gamma at q = 0.025: " + ', '.join(f'{v:.2e}' for v in pre) + f"; largest / smallest {max(pre)/min(pre):.2f} (registered <= {PR.H3_PREF:g}): "
    f"{chk('H3 same prefactor for every profile and L (q L <= 0.4)', max(pre)/min(pre) <= PR.H3_PREF, 'mine')};  sigma_gamma / q = " + ', '.join(f'{v/0.025:.3f}' for v in pre))
low2 = {r: (SG[(r, 0.0125)], slope([0.0125, 0.025], [SG[(r, 0.0125)], SG[(r, 0.025)]])) for r in PR.SCAN_LOWEST}
say("      q = 0.0125: " + ';  '.join(f"{r}: sigma_gamma {v[0]:.2e}, slope from 0.025 {v[1]:+.2f}, sigma_gamma / q {v[0]/0.0125:.3f}" for r, v in low2.items()))
sat = {f'S-{p}-{L}': ST[(f'S-{p}-{L}', 0.4)]/ALG[f'S-{p}-{L}']['S1'] for p in S.PROFILES for L in (64, 128)}
say(f"   H3 wide regime (q = 0.4, L = 64, 128): sigma_tot / S1 = " + ', '.join(f'{r} {v:.2f}' for r, v in sat.items()) + f"  (registered {PR.H3_SAT}): "
    f"{chk('H3 sigma_tot = single-pass value for q L >> 1', all(PR.H3_SAT[0] <= v <= PR.H3_SAT[1] for v in sat.values()), 'mine')}")
R.data['H3'] = dict(slopes=sl3, prefactors=dict(zip(small, pre)), q0125={r: dict(sigma_gamma=v[0], slope=v[1]) for r, v in low2.items()}, saturation=sat)

# ---------------------------------------------------------------------------- 4 sector runs
say("\n== 4. sector runs (47 starts, wave across the columns, sigma 36): loss per radian of bend ==")
say("   kappa_tr: transport loss (the bound applies to it); inter: power outside the Gamma box; intra: transport loss inside the Gamma box; sector: still among the starts at the end")
say("   rule          q     heading/c  kappa_tr   inter      intra      sector    | S1 (algebra)  kappa_tr/S1 | D(q) (algebra)  inter/D")
K = {}


def krow(geo, c, q, th, r):
    k = kap(geo, c, q, th, r)
    K[(geo, q, th, r)] = k
    a = ALG.get(r)
    extra = ''
    if a and th == 0 and f'{q:g}' in a['D_q']:
        extra = f"| {a['S1']:.2e}      {k['tr']/a['S1']:6.2f}      | {a['D_q'][f'{q:g}']:.2e}        {k['inter']/a['D_q'][f'{q:g}']:.3f}"
    elif a:
        extra = f"| {a['S1']:.2e}      {k['tr']/a['S1']:6.2f}      |"
    say(f"   {r:12s}  {q:4.2f}  {k['head']:7.4f}   {k['tr']:9.2e}  {k['inter']:9.2e}  {k['intra']:9.2e}  {k['sector']:9.2e} {extra}")


for (geo, c, q, th, r) in PR.sector_jobs():
    if c > 0 and th == 0 and geo == 'A' and q == 0.4:
        krow(geo, c, q, th, r)
ref = sector('A', 0.0, 0.4, 0.0, 'reflect')
say(f"   reading floor of 'inter' (the undislocated run's own power outside the Gamma box, per 0.1 rad): {ref['P_out']/0.1:.1e}")
say("   old core positions (columns 380 .. 700), q 0.4:")
for r in ('W16r', 'S-cos-16'):
    krow('OLD', PR.C_A, 0.4, 0.0, r)
h4r = [f'S-{p}-{L}' for p in S.PROFILES for L in (16, 32, 64, 128)] + ['S-gauss-20', 'S-gauss-24']
rat = {r: K[('A', 0.4, 0.0, r)]['tr']/ALG[r]['S1'] for r in h4r}
say(f"   H4 kappa_tr / S1 at q = 0.4, L >= 16: min {min(rat.values()):.2f}, max {max(rat.values()):.2f} (registered within a factor {PR.H4_KTR:g} of 1): "
    f"{chk('H4 kappa_tr = single-pass S1 within a factor 2 (q = 0.4, L >= 16)', all(1/PR.H4_KTR <= v <= PR.H4_KTR for v in rat.values()), 'mine')}")
for p in S.PROFILES:
    say(f"      {p:5s}: log-slope of kappa_tr in L over 16 .. 128: {slope(PR.LS[2:], [K[('A', 0.4, 0.0, f'S-{p}-{L}')]['tr'] for L in PR.LS[2:]]):+.2f}  (1/L would be -1);  over 4 .. 128: "
        f"{slope(PR.LS, [K[('A', 0.4, 0.0, f'S-{p}-{L}')]['tr'] for L in PR.LS]):+.2f}")
use = [r for r in PR.S_ALL if ('A', 0.4, 0.0, r) in K and K[('A', 0.4, 0.0, r)]['inter'] > PR.H4_FLOOR]
ratios = [K[('A', 0.4, 0.0, r)]['inter']/ALG[r]['D_q']['0.4'] for r in use]
okf, g, spread = within(ratios, PR.H4_RATIO)
say(f"   H4 kappa_inter / D(q = 0.4) over {len(use)} S rules above {PR.H4_FLOOR:g}: geometric mean {g:.3f}, min {min(ratios):.3f}, max {max(ratios):.3f}: "
    f"{chk('H4 kappa_inter / D constant within a factor 3 (sector, q = 0.4)', okf, 'caller')}")
R.data['H4'] = dict(ktr_over_S1=rat, inter_rules=use, inter_over_D=ratios)
say("\n   kappa against q (sigma 36 for q >= 0.2; sigma 72, c = 0.05 for q = 0.1):")
say("   rule          q     heading/c  kappa_tr   inter      intra      sector")
for (geo, c, q, th, r) in sorted(PR.sector_jobs(), key=lambda j: (j[4], -j[2])):
    if c > 0 and th == 0 and geo in ('A', 'B') and r.startswith('S-') and (r.endswith('-128') or r in ('S-cos-16', 'S-cos-32', 'S-gauss-32', 'S-lin-32')):
        if (geo, q, th, r) not in K:
            K[(geo, q, th, r)] = kap(geo, c, q, th, r)
        k = K[(geo, q, th, r)]
        say(f"   {r:12s}  {q:4.2f}  {k['head']:7.4f}   {k['tr']:9.2e}  {k['inter']:9.2e}  {k['intra']:9.2e}  {k['sector']:9.2e}" + ('   (sigma 72)' if geo == 'B' else ''))
for (geo, c, q, th, r) in PR.sector_jobs():
    if c > 0 and (geo, q, th, r) not in K:
        K[(geo, q, th, r)] = kap(geo, c, q, th, r)
for r in ('S-cos-128', 'S-gauss-128', 'S-cos-32'):
    qs = [(0.8, 'A'), (0.4, 'A'), (0.2, 'A'), (0.1, 'B')]
    v = [K[(g_, q, 0.0, r)]['tr'] for q, g_ in qs]
    say(f"   {r}: kappa_tr at q = 0.8, 0.4, 0.2, 0.1: " + ', '.join(f'{x:.2e}' for x in v) + f";  log-slopes per halving of q: " + ', '.join(f'{math.log2(v[i]/v[i+1]):+.2f}' for i in range(3)))
R.data['kappa'] = {f'{g_}_{q:g}_{th:g}_{r}': k for (g_, q, th, r), k in K.items()}

# ---------------------------------------------------------------------------- 5 massive
say("\n== 5. massive packets ==")
say("   core scan, coin angle th (rest energy 4 th per tick): sigma_inter and sigma_gamma, cells per start")
say("   rule          th    q       v/c     sigma_inter  x v/c      / D        | sigma_gamma  | massless sigma_inter at the same q or nearest")
MS = {}
for r in PR.SCAN_MASSIVE_RULES:
    for th, q in PR.SCAN_MASSIVE:
        s = scan(r, q, th)
        if not s:
            continue
        v = s['vy']/2
        MS[(r, th, q)] = (s['sigma_inter_x'], v, s['sigma_gamma'])
        qn = min((qq for qq in QS if SI[(r, qq)] is not None), key=lambda qq: abs(math.log(qq/q)))
        say(f"   {r:12s}  {th:3.1f}   {q:6.4f}  {v:5.3f}   {s['sigma_inter_x']:9.2e}    {s['sigma_inter_x']*v:9.2e}  " + (f"{s['sigma_inter_x']/ALG[r]['D0']:9.3f}" if r in ALG else '    -    ')
            + f"  | {s['sigma_gamma']:9.2e}    | {SI[(r, qn)]:.2e} (q {qn:g})")
R.data['massive_scan'] = {f'{r}_{th:g}_{q:g}': dict(sigma_inter=v[0], v=v[1], sigma_gamma=v[2]) for (r, th, q), v in MS.items()}
srules = [r for r in PR.SCAN_MASSIVE_RULES if r != 'reflect' and all(MS[(r, 0.2, q)][0] > PR.SCAN_FLOOR for q in (0.23, 0.115, 0.0575))]
vv = {r: [MS[(r, 0.2, q)][0]*MS[(r, 0.2, q)][1] for q in (0.23, 0.115, 0.0575)] for r in srules}
okv = all(max(x)/min(x) <= PR.H7_V for x in vv.values())
say(f"   H7 sigma_inter x v independent of q (th = 0.2, q = 0.23 -> 0.0575): largest / smallest per rule: " + ', '.join(f'{r} {max(x)/min(x):.2f}' for r, x in vv.items())
    + f"  (registered <= {PR.H7_V:g}): {chk('H7 massive: sigma_inter grows like 1/v', okv, 'mine')}")
say("      log-slope of sigma_inter in q over that range: " + ', '.join(f"{r} {slope([0.0575, 0.23], [MS[(r, 0.2, 0.0575)][0], MS[(r, 0.2, 0.23)][0]]):+.2f}" for r in srules))
mr = {r: [MS[(r, 0.2, 2*q)][0]/MS[(r, 0.1, q)][0] for q in (0.115, 0.0575)] for r in srules}
okm = all(PR.H7_MASS[0] <= x <= PR.H7_MASS[1] for v in mr.values() for x in v)
say(f"   H7 mass dependence at equal v/c: sigma_inter(th 0.2) / sigma_inter(th 0.1): " + ', '.join(f"{r} {v[0]:.2f}, {v[1]:.2f}" for r, v in mr.items())
    + f"  (registered {PR.H7_MASS}): {chk('H7 massive: sigma_inter doubles with the mass', okm, 'mine')}")
okd = True
for th, q in PR.SCAN_MASSIVE:
    rr = [MS[(r, th, q)][0]/ALG[r]['D0'] for r in PR.SCAN_MASSIVE_RULES if r != 'reflect' and MS[(r, th, q)][0] > PR.SCAN_FLOOR]
    o, g, sp = within(rr, PR.H7_RATIO)
    okd &= o
    say(f"      th {th:g}, q {q:g}: sigma_inter / D geometric mean {g:.3f}, min {min(rr):.3f}, max {max(rr):.3f}")
say(f"   H7 same Fourier-tail L-dependence (sigma_inter / D within a factor 3 across rules at each th, q): {chk('H7 massive: sigma_inter / D constant within a factor 3', okd, 'mine')}")
say("   sector runs, coin angle 0.2 (v = 0.45 c at q = 0.23):")
say("   rule          q     heading/c  kappa_tr   inter      intra      sector    | kappa_tr of the massless wave at q = 0.4, ratio")
oks = True
for q in (0.46, 0.23):
    for r in ('reflect', 'S-cos-8', 'S-cos-32', 'S-cos-128', 'S-gauss-32'):
        k, k0 = K[('A', q, 0.2, r)], K[('A', 0.4, 0.0, r)]
        oks &= 1/PR.H7_SECTOR <= k['tr']/k0['tr'] <= PR.H7_SECTOR
        say(f"   {r:12s}  {q:4.2f}  {k['head']:7.4f}   {k['tr']:9.2e}  {k['inter']:9.2e}  {k['intra']:9.2e}  {k['sector']:9.2e} | {k0['tr']:.2e}  {k['tr']/k0['tr']:.2f}")
say(f"   H7 sector: kappa_tr(massive) within a factor {PR.H7_SECTOR:g} of the massless value for every rule: {chk('H7 sector: massive kappa_tr within a factor 2.5 of massless', oks, 'mine')}")

# ---------------------------------------------------------------------------- 6 the bound at simulated q
say("\n== 6. the bound kappa < 2.3e-6 at simulated wavelengths ==")
ktr_all = {k_: v['tr'] for k_, v in K.items() if k_[3] != 'reflect'}
kmin = min(ktr_all, key=ktr_all.get)
stot = {(r, q): ST[(r, q)] for r in PR.SCAN_RULES for q in QS if ST[(r, q)] is not None}
smin = min(stot, key=stot.get)
say(f"   smallest kappa_tr in any sector run: {ktr_all[kmin]:.2e} ({kmin[3]}, q {kmin[1]:g}, coin angle {kmin[2]:g});  smallest total cross-section in any core scan: {stot[smin]:.2e} ({smin[0]}, q {smin[1]:g})")
met = min(ktr_all[kmin], stot[smin]) < PR.BOUND
say(f"   H5 bound met for the total loss at a simulated q: {met} (registered: not met): {chk('H5 total loss above 2.3e-6 at every simulated q', not met, 'mine')}")
lowq = {r: SI[(r, 0.025)] for r in ('S-cos-32', 'S-cos-64', 'S-gauss-32', 'S-gauss-64')}
say(f"   inter-valley part alone at q = 0.025: " + ', '.join(f'{r} {v:.2e}' for r, v in lowq.items()) + f"  (registered: all below {PR.BOUND:g}): "
    f"{chk('H5 inter-valley part below 2.3e-6 for cos and gauss, L >= 32', all(v < PR.BOUND for v in lowq.values()), 'mine')}")
below = sorted([(r, q) for (r, q), v in SI.items() if v is not None and v < PR.BOUND and r.startswith('S-')])
say(f"   S rules with sigma_inter below 2.3e-6 at some simulated q: " + ', '.join(sorted({r for r, q in below}, key=lambda r: (r.split('-')[1], int(r.split('-')[2])))))
R.data['H5'] = dict(kappa_tr_min=ktr_all[kmin], kappa_tr_min_run=list(kmin), sigma_tot_min=stot[smin], sigma_tot_min_run=list(smin))

# ============================================================================ POST-HOC and extrapolation (nothing below was registered)
say("\n" + "="*100)
say("POST-HOC (designed after the registered runs above were seen; nothing below was registered)")
say("="*100)
PH = os.path.join(S.HERE, 'results', 'posthoc')


def ph(geo, c, q, th, rule):
    fn = os.path.join(PH, sector_key(geo, c, q, th, rule) + '.json')
    return json.load(open(fn)) if os.path.exists(fn) else None


say("Why: in the sector runs the power outside the Gamma box does not follow the row-direction Fourier tail D (H4 failed by many decades for smooth")
say("profiles).  The same runs were repeated with the tapered spectrum split by valley.  Y = (0, pi): reached without any roughness along the row,")
say("because the splice is ONE ROW thick; H = (+-pi/2, +-pi/2) and X = (pi, 0), M = (pi, pi): need a Fourier component of the row profile at K_x = pi/2 or pi.")
say("At q = 0.8 the wave itself lies outside the Gamma box (pi/4 = 0.785), so the registered inter / intra split is not meaningful there (negative 'inter').")
say("\n== P1. sector runs, valley-resolved: loss per radian of bend ==")
say("   rule          q     kappa_tr   | Y (0,pi)   H (pi/2,..)  X + M      | D(q) (algebra)   H / D")
VAL = {}
for (geo, q, th, r) in [('A', 0.4, 0.0, 'S-cos-8'), ('A', 0.4, 0.0, 'S-cos-32'), ('A', 0.4, 0.0, 'S-cos-128'), ('A', 0.4, 0.0, 'S-gauss-32'), ('A', 0.4, 0.0, 'S-gauss-128'),
                        ('A', 0.4, 0.0, 'S-lin-128'), ('A', 0.2, 0.0, 'S-cos-8'), ('A', 0.2, 0.0, 'S-cos-32'), ('B', 0.1, 0.0, 'S-cos-8'), ('B', 0.1, 0.0, 'S-cos-32'), ('A', 0.23, 0.2, 'S-cos-32')]:
    p = ph(geo, PR.C_A if geo == 'A' else PR.C_B, q, th, r)
    ref = sector(geo, 0.0, q, th, 'reflect')
    b = abs(p['head'])
    v = p['valleys']
    kt, kY, kH, kX = (p['L_tr'] - ref['L_tr'])/b, v['Y']/b, (v['H_fwd'] + v['H_back'])/b, (v['X'] + v['M'])/b
    VAL[(r, q, th)] = dict(tr=kt, Y=kY, H=kH, X=kX)
    Dq = ALG[r]['D_q'].get(f'{q:g}') if th == 0 else None
    say(f"   {r:12s}  {q:4.2f}  {kt:9.2e}  | {kY:9.2e}  {kH:9.2e}    {kX:9.2e}  | " + (f"{Dq:.2e}         {kH/Dq:8.2f}" if Dq else '(D at q 0.1 not tabulated)' if th == 0 else '(massive, coin angle 0.2)'))
refv = ph('A', 0.0, 0.4, 0.0, 'reflect')['valleys']
say(f"   undislocated mesh, q 0.4 (reading floor, per 0.1 rad): Y {refv['Y']/0.1:.1e}, H {(refv['H_fwd'] + refv['H_back'])/0.1:.1e}, X + M {(refv['X'] + refv['M'])/0.1:.1e}")
for r in ('S-cos-8', 'S-cos-32'):
    y = [VAL[(r, q, 0.0)]['Y'] for q in (0.4, 0.2, 0.1)]
    say(f"   {r}: valley Y at q = 0.4, 0.2, 0.1: " + ', '.join(f'{x:.2e}' for x in y) + f";  log-slopes per halving of q: {math.log2(y[0]/y[1]):+.2f}, {math.log2(y[1]/y[2]):+.2f}")
yL = [VAL[(r, 0.4, 0.0)]['Y'] for r in ('S-cos-8', 'S-cos-32', 'S-cos-128')]
say(f"   valley Y against L (raised cosine, q = 0.4; L = 8, 32, 128): " + ', '.join(f'{x:.2e}' for x in yL) + f";  log-slope in L {slope([8, 32, 128], yL):+.2f}: the row length does not remove it.")
R.data['posthoc_valleys'] = {f'{r}_{q:g}_{th:g}': v for (r, q, th), v in VAL.items()}

say("\n== P2. bending geometry in the long-wave regime (q L down to 0.8): S-cos-8 ==")
k8 = [K[('A', 0.4, 0.0, 'S-cos-8')]['tr'], K[('A', 0.2, 0.0, 'S-cos-8')]['tr'], VAL[('S-cos-8', 0.1, 0.0)]['tr']]
say(f"   kappa_tr at q = 0.4, 0.2, 0.1 (the last with sigma 72): " + ', '.join(f'{x:.3e}' for x in k8) + f";  kappa_tr / q = {k8[0]/0.4:.3f}, {k8[1]/0.2:.3f}, {k8[2]/0.1:.3f};  "
    f"log-slopes per halving {math.log2(k8[0]/k8[1]):+.2f}, {math.log2(k8[1]/k8[2]):+.2f}")
small2 = {r: K[('A', 0.2, 0.0, r)]['tr'] for r in ('S-cos-8', 'S-cos-16', 'S-gauss-16')}
say(f"   other rules with q L <= 3.2 at q = 0.2: " + ', '.join(f'{r} {v:.3e}' for r, v in small2.items()) + "  (the same within 16 %: profile and L stop mattering)")
say(f"   wide splices at the same q are BELOW this, and rise towards it as q falls: S-cos-128 kappa_tr = {K[('A', 0.4, 0.0, 'S-cos-128')]['tr']:.2e}, {K[('A', 0.2, 0.0, 'S-cos-128')]['tr']:.2e}, "
    f"{K[('B', 0.1, 0.0, 'S-cos-128')]['tr']:.2e} at q = 0.4, 0.2, 0.1 (q L = 51, 26, 13).")
coef_col = SG[('S-cos-16', 0.0125)]/0.0125
coef_bend = k8[2]/0.1
R.data['posthoc_longwave'] = dict(cos8_kappa_tr=k8, coef_bend=coef_bend, coef_columns=coef_col)

say("\n== P3. q-dependence of the inter-valley part in the core scan, halving by halving ==")
for r in ('S-lin-32', 'S-cos-16', 'S-lin-8', 'S-gauss-16', 'S-cos-32', 'S-lin-128'):
    qq = [q for q in QS if SI[(r, q)] is not None and q <= 0.1]
    y = [SI[(r, q)] for q in qq]
    say(f"   {r:11s} sigma_inter at q = " + ', '.join(f'{q:g}' for q in qq) + ": " + ', '.join(f'{v:.2e}' for v in y) + ";  slopes " + ', '.join(f'{math.log2(y[i]/y[i+1]):+.2f}' for i in range(len(y) - 1))
        + f";  last value / D = {y[-1]/ALG[r]['D0']:.4f}")
say("   The fall slows with every halving (it is not a clean power law): a q-independent floor of order 0.003 - 0.03 x D is not excluded.  'reflect' has such a floor at 1 cell.")

say("\n== what the runs say (written after them) ==")
say(f"1. Inter-valley conversion along the row follows the Fourier tail of the splice at the valley separation: sigma_inter / D stays within a factor {R.data['H1_spread_q0.05']:.2f}")
say(f"   of its mean ({R.data['H1_ratio_q0.05']['gmean']:.3f} at q = 0.05; registered limit 3) while D changes by 13 decades; lin falls like L^{sl:.2f}, cos like L^{sc:.2f}, gauss faster than any power "
    f"({SI[('S-gauss-8', 0.05)]:.1e} at L = 8 to {SI[('S-gauss-64', 0.05)]:.1e} at L = 64).")
say("2. It is NOT the whole inter-valley loss in the bending geometry: a one-row splice also feeds the valley at (0, pi), about "
    f"{VAL[('S-cos-128', 0.4, 0.0)]['Y']:.1e} - {VAL[('S-cos-8', 0.4, 0.0)]['Y']:.1e} per radian at q = 0.4")
say("   whatever the row length; that part falls with wavelength like q^2.4 .. q^2.9.")
say(f"3. Intra-valley loss is what remains.  Long waves (q L <~ 1) see every rest-exact splice as the same point defect: {coef_col:.3f} q cells per start for a wave along")
say(f"   the columns (same for all profiles and L, massless and massive, exponent 1.00 down to q = 0.0125), about {coef_bend:.2f} q per radian across the columns (S-cos-8, one rule,")
s1L = [ALG[f'S-{p}-128']['S1']*128 for p in S.PROFILES]
say(f"   three q, last slope +1.1).  Wide splices (q L >> 1) lose LESS than that (about the single-pass value S1 = {min(s1L):.2f}/L .. {max(s1L):.2f}/L), so at fixed q the loss falls only like L^-1 .. L^-1.6.")
mg = {f'th {th:g}, q {q:g}': MS[('S-cos-8', th, q)][2]/q for th, q in PR.SCAN_MASSIVE}
say("   Massive packets, core scan, S-cos-8: sigma_gamma / q = " + ', '.join(f'{v:.3f} ({k})' for k, v in mg.items()) + ": the same law in the de Broglie wavenumber.")
R.data['massive_gamma_over_q'] = mg
say("\n== extrapolation (arithmetic on the fitted laws; NOT measurements) ==")
for p in S.PROFILES:
    kk = [K[('A', 0.4, 0.0, f'S-{p}-{L}')]['tr'] for L in PR.LS[2:]]
    spl = slope(PR.LS[2:], kk)
    Lneed = 128*(kk[-1]/PR.BOUND)**(-1/spl)
    reach = ALG[f'S-{p}-128']['reach']*math.sqrt(Lneed/128)
    say(f"   by length alone at q = 0.4, {p:5s}: kappa_tr(128) = {kk[-1]:.2e}, slope {spl:+.2f} -> L = {Lneed:.1e} columns for 2.3e-6; reach of that rule (sqrt(L) law) about {reach:.0f} cells: not a local rule.")
    R.data.setdefault('extrap_L', {})[p] = dict(L=Lneed, reach=reach, slope=spl)
LP = 1.616e-35
qb_col, qb_bend = PR.BOUND/coef_col, PR.BOUND/coef_bend
say(f"   by wavelength at fixed short L: {coef_col:.3f} q < 2.3e-6 for q < {qb_col:.1e} (wavelength > {2*math.pi/qb_col:.1e} cells);  {coef_bend:.2f} q < 2.3e-6 for q < {qb_bend:.1e} (wavelength > {2*math.pi/qb_bend:.1e} cells).")
say(f"   The longest wave simulated has q = 0.0125 (500 cells): the bound lies {math.log10(0.0125/qb_bend):.1f} decades of q beyond it.")
phys = [('sunlight, 500 nm', 500e-9), ('thermal infrared, 10 um', 10e-6), ('nucleon at the Earth orbital speed 29.8 km/s (de Broglie 1.33e-11 m)', 6.626e-34/(1.6726e-27*2.978e4)),
        ('nucleon inside a nucleus (Fermi momentum 250 MeV/c, 5.0e-15 m)', 2*math.pi*197.327e-15/250), ('nucleon Compton wavelength 1.32e-15 m', 1.3214e-15)]
say("   Planck-size cells (1.616e-35 m): wave, q in radians per cell, loss per radian if the linear law held all the way (columns law .. bending law):")
R.data['extrap_phys'] = {}
for name, lam in phys:
    qv = 2*math.pi*LP/lam
    say(f"      {name:68s} q = {qv:.1e}   kappa = {coef_col*qv:.1e} .. {coef_bend*qv:.1e}   ({math.log10(0.0125/qv):.0f} decades below the simulated range)")
    R.data['extrap_phys'][name] = dict(q=qv, kappa_low=coef_col*qv, kappa_high=coef_bend*qv)
dec = [math.log10(PR.BOUND/v['kappa_high']) for v in R.data['extrap_phys'].values()]
say("   So: no splice length that is plausible as a local rule reaches 2.3e-6 at the simulated wavelengths; a short smooth splice reaches it only through the")
say(f"   wavelength law, which would put Planck-cell physics {min(dec):.0f} - {max(dec):.0f} decades inside the bound - an extrapolation over 17 - 27 decades of q from 1.5 decades of data.")
R.data['extrap_decades_inside'] = [min(dec), max(dec)]
low = {'cos': [(L, min(SI[(f'S-cos-{L}', q)] for q in QS if SI[(f'S-cos-{L}', q)] is not None)) for L in (8, 12, 16, 24, 32)],
       'gauss': [(L, min(SI[(f'S-gauss-{L}', q)] for q in QS if SI[(f'S-gauss-{L}', q)] is not None)) for L in (16, 20, 24, 32)],
       'lin': [(L, min(SI[(f'S-lin-{L}', q)] for q in QS if SI[(f'S-lin-{L}', q)] is not None)) for L in (32, 64, 128)]}
for p, v in low.items():
    first = next((L for L, x in v if x < PR.BOUND), None)
    say(f"   inter-valley part (wave along the columns), each rule at the longest wave it was run at (q 0.05, 0.025 or 0.0125), {p:5s}: " + ', '.join(f'L {L}: {x:.1e}' for L, x in v) + f"  -> below 2.3e-6 from L = {first}")
    R.data.setdefault('inter_first_L', {})[p] = first
say("   The shortest rules that do that: S-cos-12 (share of probability moving more than 1 / 2 / 4 cells, worst slot: "
    + ' / '.join(f"{ALG['S-cos-12']['hop'][d][1]:.1e}" for d in ('1', '2', '4')) + f", reach {ALG['S-cos-12']['reach']} cells), S-cos-16 ("
    + ' / '.join(f"{ALG['S-cos-16']['hop'][d][1]:.1e}" for d in ('1', '2', '4')) + f", reach {ALG['S-cos-16']['reach']}), S-gauss-24 ("
    + ' / '.join(f"{ALG['S-gauss-24']['hop'][d][1]:.1e}" for d in ('1', '2', '4')) + f", reach {ALG['S-gauss-24']['reach']}).")
say("   Caveats: 2D walk, one-row splices only (a splice also smooth along the columns was not built); the bending-geometry long-wave law rests on one rule and q L >= 0.8;")
say("   the inter-valley fall with q slows down (P3); kappa_tr counts what is still among the starts at the end as lost; sim_tenflow's 1.04e19 W per unit kappa was not rechecked here.")

R.close()
