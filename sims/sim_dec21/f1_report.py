"""F1 report: tables, power laws and the registered comparisons from results/f1_rows_*.json (written by f1_pair.py) and f1_weights.json.
-> results/f1_pair.txt, .json.   Pre-registration: prereg_f1.py."""
import json, math, os
import numpy as np
import prereg_f1 as PR
from common import Report, RES, logslope, theta_nucleon, tick_of_cell, CELL_BOUND_M

R = Report('f1_pair')
say = R.say
D = {k: json.load(open(os.path.join(RES, f'f1_rows_{k}.json'))) for k in ('wilson', 'twisted', 'control')}
Wt = json.load(open(os.path.join(RES, 'f1_weights.json')))
TH = list(PR.THETAS)
FIT = [t for t in TH if PR.FIT_RANGE[1] <= t <= PR.FIT_RANGE[0]]
THN = dict(planck=theta_nucleon(1.0), cell=theta_nucleon(tick_of_cell(CELL_BOUND_M)))


def line(kind, bond, beta, key='dR'):
    rows = {r['th']: r for r in D[kind]['rows'] if r['bond'] == bond and r.get('line', 'beta') == 'beta' and abs(r['beta'] - beta) < 1e-12 and not r.get('none')}
    return [rows[t][key] if t in rows else float('nan') for t in TH]


def expo(kind, bond, beta, key='dR'):
    v = line(kind, bond, beta, key)
    x = [t for t, y in zip(TH, v) if t in FIT and np.isfinite(y)]
    y = [y for t, y in zip(TH, v) if t in FIT and np.isfinite(y)]
    return logslope(x, y) if len(x) >= 3 else float('nan')


say("== F1-0 code checks ==")
ok = True
for kind in ('wilson', 'twisted'):
    for c in D[kind]['checks']['beta']:
        good = abs(c['beta']/c['stored'] - 1) <= c['tol']
        ok &= good
        say(f"   {kind:8s} contact th {c['th']:g} Phi {c['Phi']}: beta {c['beta']:.5e} against the critique's {c['stored']:.4e} ({c['beta']/c['stored'] - 1:+.1e})")
say(f"   exact condition reproduces the critique's binding fractions: {R.check('F1-0 beta against the critique', ok)}")
c = D['wilson']['checks']['contact_R']
say(f"   contact, wilson, Phi 0.6, th 1e-3: (R - 1)/beta = {c['dR']:+.3f} = {c['dW']:+.3f} (weight) {c['dI']:+.3f} (inertia)   (critique -2.76 +- 0.15): "
    f"{R.check('F1-0 contact (R-1)/beta = -2.76', abs(c['dR'] - PR.CHECK_CONTACT_R[0]) <= PR.CHECK_CONTACT_R[1])}")
cc = D['control']['checks']['composite']
say(f"   sim_composite's tick, Phi 0.6: E_b/2m = {', '.join(f'{x['ratio']:.6f}' for x in cc)} against stored {', '.join(f'{x['stored']:.6f}' for x in cc)}: "
    f"{R.check('F1-0 control tick reproduces sim_composite', all(abs(x['ratio'] - x['stored']) <= PR.CHECK_COMPOSITE_TOL for x in cc))}")
rr = [r for r in D['control']['rows'] if r.get('line') == 'Phi']
say("      its R at m = 0.2, 0.1, 0.05, 0.025: " + ', '.join(f"{r['R']:.5f}" for r in rr) + "   (sim_composite l1.txt: 1.00569, 1.00406, 1.00238, 1.00129, from ring second differences)")
rg = [x for k in ('wilson', 'twisted') for x in D[k]['checks']['ring']]
say(f"   Z_2 bond, th 0.05: exact condition against a sparse ring of 3072 with the same real-space bond vector: beta differs by at most "
    f"{max(abs(x['beta_ring'] - x['beta']) for x in rg):.1e} (<= {PR.CHECK_RING}): {R.check('F1-0 exact condition = ring for the new bond', all(abs(x['beta_ring'] - x['beta']) <= PR.CHECK_RING for x in rg))}")
for k in ('wilson', 'twisted'):
    q = D[k]['checks']['quadrature']
    say(f"   quadrature, {k} Z_2 th 1e-4 beta 0.002: (R - 1)/beta {q['Na']:+.5e} (4000 nodes), {q['Nb']:+.5e} (8000);  (I - 1)/beta {q['dIa']:+.3e}, {q['dIb']:+.3e}")
R.data['thN'] = THN

say("\n== F1-1 (R - 1)/beta on lines of fixed binding fraction beta; columns th = " + ', '.join(f'{t:g}' for t in TH) + " ==")
say("   bonds: contact = (ab, ba) at c1_pair's placement;  contact@10 = the same between the two shifts;  S_n = same-sign contact cut at |r| <= n;")
say("   Z_n = contact projected on the exact null space of the window |r| <= n (built at th = 0);  Z_2@10 = Z_2 built for placement 10;")
say("   Zth_2 = Z_2 rebuilt at every th;  pos = contact projected on the positive band;  Sth = same-sign projection at every (th, K)")
tab = {}
for kind in ('wilson', 'twisted'):
    say(f"   -- {kind} gadget --")
    bonds = []
    for r in D[kind]['rows']:
        if r['bond'] not in bonds:
            bonds.append(r['bond'])
    for b in bonds:
        for beta in PR.BETAS:
            v = line(kind, b, beta)
            if not np.isfinite(v).any():
                continue
            e, eW = expo(kind, b, beta), expo(kind, b, beta, 'dW')
            tab[f'{kind}|{b}|{beta}'] = dict(dR=v, dW=line(kind, b, beta, 'dW'), dI=line(kind, b, beta, 'dI'), Phi=line(kind, b, beta, 'Phi'), v_odd=line(kind, b, beta, 'v_odd'), exp_R=e, exp_W=eW)
            say(f"   {b:10s} beta {beta:<5g}: " + ' '.join(f"{x:+.2e}" for x in v) + f"   log-slope th <= {FIT[0]:g}: {e:+.2f} (weight part {eW:+.2f});  Phi {tab[f'{kind}|{b}|{beta}']['Phi'][-1]:.3f} at th 1e-4")
say("   -- control: sim_composite's tick, contact --")
for beta in PR.BETAS:
    v = line('control', 'contact', beta)
    tab[f'control|contact|{beta}'] = dict(dR=v, dW=line('control', 'contact', beta, 'dW'), dI=line('control', 'contact', beta, 'dI'), Phi=line('control', 'contact', beta, 'Phi'), exp_R=expo('control', 'contact', beta), exp_W=expo('control', 'contact', beta, 'dW'))
    say(f"   {'contact':10s} beta {beta:<5g}: " + ' '.join(f"{x:+.2e}" for x in v) + f"   log-slope: {tab[f'control|contact|{beta}']['exp_R']:+.2f}")
R.data['table'] = tab
R.data['thetas'] = TH

say("\n== F1-2 registered comparisons ==")
zero = all(abs(Wt['candidates'][f'{k}_Z_2']['weights'][0]) < 1e-12 for k in ('wilson', 'twisted'))
say(f"   P1  a bond form with zero mixed-sign weight under a gadget: Z_2 at th = 0 has weight {Wt['candidates']['wilson_Z_2']['weights'][0]:.0e} (wilson), "
    f"{Wt['candidates']['twisted_Z_2']['weights'][0]:.0e} (twisted); at th > 0 it is {Wt['candidates']['wilson_Z_2']['weights'][3]/1e-6:.1f} th^2, {Wt['candidates']['twisted_Z_2']['weights'][3]/1e-6:.1f} th^2: "
    f"{R.check('P1 a bond form with zero mixed-sign weight exists (at th = 0, K = 0)', zero)}")
say("       no placement of the plain contact does it (floor 2e-3 at placements 4, 10, 11; 0.2 at c1_pair's), and no truncation S_n (9e-4 at n = 8, 4e-5 at n = 16).")


def extrap(kind, b, beta, thN):
    t = tab[f'{kind}|{b}|{beta}']
    return abs(t['dR'][-1])*(thN/TH[-1])**t['exp_R']


for b, who, lab in (('S_16', 'mine', 'registered form'), ('Z_2', 'mine', 'post-registration form of the same idea'), ('Z_4', 'mine', 'post-registration')):
    ex = [tab[f'{k}|{b}|{beta}']['exp_R'] for k in ('wilson', 'twisted') for beta in PR.BETAS]
    say(f"   M4  {b} ({lab}): log-slopes of |(R - 1)/beta| {', '.join(f'{e:+.2f}' for e in ex)} (registered {PR.M4_EXP}): "
        f"{R.check(f'M4 {b}: (R-1)/beta falls as th^1', all(PR.M4_EXP[0] <= e <= PR.M4_EXP[1] for e in ex), who)}")
say("       S_16 turns up again below th ~ 3e-3: its th-independent weight 3.6e-5 acts like the contact's 0.2, only later.  A bond must be an exact null vector.")
best = {}
for kind in ('wilson', 'twisted'):
    for b in ('Z_2', 'Z_4', 'Z_2@10'):
        for beta in PR.BETAS:
            t = tab[f'{kind}|{b}|{beta}']
            # Anchor the fitted power law at the last point, as in extrap().
            coef = abs(t['dR'][-1]) / TH[-1]**t['exp_R']
            best[f'{kind}|{b}|{beta}'] = dict(exp=t['exp_R'], coef=coef, planck=extrap(kind, b, beta, THN['planck']), cell=extrap(kind, b, beta, THN['cell']),
                                              cell_reg=extrap(kind, b, beta, PR.TH_N['cell']))
            say(f"       {kind:8s} {b:7s} beta {beta:<5g}: |(R-1)/beta| ~ {coef:.4g} th^{t['exp_R']:.5f} anchored at th = {TH[-1]:g};  extrapolated to th_N: "
                f"{best[f'{kind}|{b}|{beta}']['planck']:.1e} (Planck tick, th_N {THN['planck']:.2e}),  {best[f'{kind}|{b}|{beta}']['cell']:.1e} (cell 8e-28 m, th_N {THN['cell']:.2e})")
R.data['extrapolation'] = best
z = [v for k, v in best.items() if '|Z_2|' in k]
emin = min(v['exp'] for v in z)
say(f"   P2  Z_2: smallest log-slope {emin:.2f};  needed {PR.P_EXP[0]} (Planck tick): {R.check('P2 exponent >= 0.58', emin >= PR.P_EXP[0])};   needed {PR.P_EXP[1]} (cell bound): "
    f"{R.check('P2 exponent >= 0.96', emin >= PR.P_EXP[1])}")
say(f"       at th_N against {PR.ETA_NEED:.1e}: Planck tick, largest {max(v['planck'] for v in z):.1e}: {R.check('P2 below 3.1e-12 at the Planck tick', max(v['planck'] for v in z) < PR.ETA_NEED)};   "
    f"cell bound, {min(v['cell'] for v in z):.1e} to {max(v['cell'] for v in z):.1e}: {R.check('P2 below 3.1e-12 at the cell bound', max(v['cell'] for v in z) < PR.ETA_NEED)}")
say(f"       (th_N at the cell bound: {THN['cell']:.2e} with cell = c tick / 2, c = 2 cells per tick; prereg_f1.py carried c1_band.txt's {PR.TH_N['cell']:.2e}, which is tick = cell / c.")
say(f"        With that value the range would be {min(v['cell_reg'] for v in z):.1e} to {max(v['cell_reg'] for v in z):.1e}.)")
fac = [v['cell']/PR.ETA_NEED for v in z]
say(f"   M4  my registered guess at the cell bound, within a factor {PR.M4_CELL_FACTOR:g} of 3.1e-12: ratios {min(fac):.2f} to {max(fac):.2f}: "
    f"{R.check('M4 cell-bound extrapolation within a factor 30 of the bound', all(1/PR.M4_CELL_FACTOR <= f <= PR.M4_CELL_FACTOR for f in fac), 'mine')}")
cmin = min(abs(x) for k in ('wilson', 'twisted') for beta in PR.BETAS for x, t in zip(tab[f'{k}|contact|{beta}']['dR'], TH) if t <= 1e-2)
say(f"   M5  plain contact with gadgets, th <= 1e-2: smallest |(R - 1)/beta| = {cmin:.2f} (>= {PR.M5_FLOOR}), growing as th falls: {R.check('M5 plain contact does not recover', cmin >= PR.M5_FLOOR, 'mine')}")
c10 = [tab[f'{k}|contact@10|0.002']['dR'] for k in ('wilson', 'twisted')]
say(f"       contact between the two shifts (weight 2.5e-3): best {min(abs(x) for v in c10 for x in v):.3f} near th = 0.0125, then {abs(c10[0][-1]):.1f} / {abs(c10[1][-1]):.1f} at th = 1e-4: it also fails, later.")
ep = [tab[f'{k}|pos|0.002']['exp_W'] for k in ('wilson', 'twisted')]
lim = [tab[f'{k}|pos|0.002']['dR'][-1] for k in ('wilson', 'twisted')]
say(f"   M6  positive-band bond: log-slope of the weight part {ep[0]:+.2f}, {ep[1]:+.2f} (< {PR.M6_EXP_MAX}); (R - 1)/beta -> {lim[0]:+.3f}, {lim[1]:+.3f} at th = 1e-4: "
    f"{R.check('M6 positive-band bond runs with ln th', all(e < PR.M6_EXP_MAX for e in ep), 'mine')}")
st = [tab[f'{k}|Sth|0.002'] for k in ('wilson', 'twisted')]
say(f"       same-sign projection at every K (Sth): weight part falls as th^{st[0]['exp_W']:.2f} but the inertia part stays at {st[0]['dI'][-1]:+.3f}, {st[1]['dI'][-1]:+.3f}: "
    "zero mixed weight must hold at K = 0 only; forcing it at every K breaks the pair's inertia.")
vw = max(abs(x) for key, t in tab.items() if key.startswith('wilson') for x in t['v_odd'] if np.isfinite(x))
vt = [abs(x)/beta for beta in PR.BETAS for x in tab[f'twisted|Z_2|{beta}']['v_odd']]
vc = tab['twisted|contact|0.002']['v_odd']
say(f"   M7  K-odd term v_odd = dE_b/dK(0): wilson, every bond: at most {vw:.1e} (<= {PR.M7_WILSON}): {R.check('M7 no K-odd term with the even band', vw <= PR.M7_WILSON, 'mine')};")
say(f"       twisted, plain contact beta 0.002: {', '.join(f'{x:+.1e}' for x in vc)} (grows as th falls);  twisted Z_2: |v_odd|/beta at most {max(vt):.3f} (<= {PR.M7_TWISTED}), "
    f"= {vt[len(TH) - 1]/TH[-1]:.2f} th at th = 1e-4: {R.check('M7 twisted K-odd term small with Z_2', max(vt) <= PR.M7_TWISTED, 'mine')}")
ec = [tab[f'control|contact|{beta}']['exp_R'] for beta in PR.BETAS]
say(f"   M8  control tick: log-slopes {ec[0]:+.2f}, {ec[1]:+.2f} (registered {PR.M8_EXP}; sim_composite m^0.9): {R.check('M8 ungapped control falls as th^0.9', all(PR.M8_EXP[0] <= e <= PR.M8_EXP[1] for e in ec), 'mine')}")
for beta in PR.BETAS:
    control = abs(tab[f'control|contact|{beta}']['dR'][-1])
    ratios = [abs(tab[f'{k}|Z_2|{beta}']['dR'][-1]) / control for k in ('wilson', 'twisted')]
    say(f"       At th = {TH[-1]:g}, beta {beta:g}: control |(R-1)/beta| = {control:.4g}, "
        f"Z_2 / control = {ratios[0]:.2f} (wilson), {ratios[1]:.2f} (twisted).")
say("\n   Scope: 1D, two walkers, one bond family, binding fractions 0.2 % and 1 %.  The extrapolation over 8 (cell bound) to 16 (Planck tick) decades in th assumes")
say("   the th^1 law continues; it is exact arithmetic on the band only down to th = 1e-4.  'If nuclei behaved like the 1D toy' applies to every eta number here.")
R.close()
