"""L6: Eotvos-style difference between two binding strengths, and what the measured slopes mean against MICROSCOPE.
Reads results/l1.json (coin world, world A).  Writes results/l4.txt, l4.json."""
import json
import math
import os

import l_thresholds as TH
from l_common import Report, RES

R = Report('l4')
say = R.say
rows = json.load(open(os.path.join(RES, 'l1.json')))['rows']
MS = sorted({b['m'] for b in rows}, reverse=True)
get = lambda world, phi, n, m: next(b for b in rows if b['world'] == world and b['phi'] == phi and b['n'] == n and b['m'] == m)
WA, SL = 'A', 'slope'
sig = math.hypot(TH.MICROSCOPE['stat'], TH.MICROSCOPE['syst'])
per_beta = sig/TH.TI_PT_BINDING_DIFF
say(f"== L6 Eotvos-style difference: eta_sim = R(phi 0.9) - R(phi 0.6), slope = eta_sim / (difference of binding fractions) ==")
say(f"   MICROSCOPE eta(Ti, Pt) = ({TH.MICROSCOPE['eta']:.1e} +- {TH.MICROSCOPE['stat']:.1e} +- {TH.MICROSCOPE['syst']:.1e}), {TH.MICROSCOPE['ref']};  combined 1 sigma {sig:.2e};")
say(f"   Ti-Pt difference of nuclear binding fractions {TH.TI_PT_BINDING_DIFF:g} (recalled, from the plan)  ->  allowed violation per unit binding fraction ~ {per_beta:.1e}")
out = []
for world in ('coin', 'A'):
    p1, p2 = TH.PHI[world]
    for n in (0, 1, 2):
        line = f"   world {world:4s} n = {n}:"
        for m in MS:
            a, b = get(world, p1, n, m), get(world, p2, n, m)
            eta, dbeta = b['R'] - a['R'], b['beta'] - a['beta']
            out.append(dict(world=world, n=n, m=m, eta=eta, dbeta=dbeta, slope=eta/dbeta, eta_TiPt=eta/dbeta*TH.TI_PT_BINDING_DIFF, over_microscope=abs(eta/dbeta)*TH.TI_PT_BINDING_DIFF/sig))
            line += f"  m {m}: eta {eta:+.5f}, slope {eta/dbeta:+.3f}"
        say(line)
R.data['rows'] = out
g = lambda world, n, m: next(o for o in out if o['world'] == world and o['n'] == n and o['m'] == m)
say("\n== registered comparisons ==")
e = [abs(g('coin', 0, m)['eta']) for m in MS]
say(f"   coin n = 0: |eta_sim| at m = 0.05: {abs(g('coin', 0, 0.05)['eta']):.2e} (<= {TH.L6_UNIVERSAL_ETA:g}): {R.check('L6 universal rule: eta small at m = 0.05', abs(g('coin', 0, 0.05)['eta']) <= TH.L6_UNIVERSAL_ETA, 'mine')}; "
    f"decreasing with m ({', '.join(f'{x:.2e}' for x in e)}): {R.check('L6 universal rule: eta decreases with m', all(e[i + 1] < e[i] for i in range(len(e) - 1)), 'mine')}; "
    f"local exponents {', '.join(f'{math.log(e[i]/e[i + 1])/math.log(2):.2f}' for i in range(len(e) - 1))}")
for n, want in TH.L6_SLOPE.items():
    sl = [g('coin', n, m)['slope'] for m in MS]
    ok = all(abs(x/want - 1) <= TH.L6_SLOPE_TOL for x in sl)
    say(f"   coin n = {n}: slope = {', '.join(f'{x:+.3f}' for x in sl)} (registered {want:+.1f} within {TH.L6_SLOPE_TOL:.0%}): {R.check(f'L6 slope for n = {n}', ok)}")
say("\n== what it means (written after the runs) ==")
mref = MS[-1]
for n in (1, 2):
    o = g('coin', n, mref)
    say(f"   coin world, bond slowed by f^{n}: slope {o['slope']:+.2f} -> eta(Ti, Pt) ~ {o['eta_TiPt']:+.1e}, {o['over_microscope']:.1e} x the MICROSCOPE 1 sigma")
o, o2 = g('coin', 0, mref), g('coin', 0, MS[-2])
p = math.log(abs(o2['slope'])/abs(o['slope']))/math.log(2)
m_max = mref*(per_beta/abs(o['slope']))**(1/p)
R.data['universal'] = dict(m_ref=mref, slope=o['slope'], exponent=p, m_max=m_max, cell_max_m=m_max*2.10e-16, per_beta=per_beta, sigma=sig)
say(f"   coin world, bond not slowed (n = 0): slope {o['slope']:+.4f} at m = {mref}, falling as m^{p:.2f} (last halving): a lattice residual, not a rule violation.")
say(f"   If the residual keeps that power and nuclear binding behaved like this 1D contact bond, |slope| <= {per_beta:.1e} needs m <= {m_max:.1e} per tick,")
say(f"   i.e. a tick no longer than {m_max:.1e} of a nucleon's Compton period (cell <~ {m_max*2.10e-16:.0e} m).  A Planck-size cell (m ~ 8e-20) would give slope ~ {abs(o['slope'])*(8e-20/mref)**p:.0e}.")
for n in (0, 1, 2):
    o = g('A', n, mref)
    say(f"   world A, n = {n}: slope {o['slope']:+.2f} at m = {mref} ({', '.join(f'{g(WA, n, m)[SL]:+.2f}' for m in MS)} over m = {MS}) -> eta(Ti, Pt) ~ {o['eta_TiPt']:+.1e}")
R.close()
