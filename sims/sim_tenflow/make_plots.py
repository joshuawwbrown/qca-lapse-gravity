"""Plots for Plan M (static PNG; one colour per rule in every panel, fixed order; neutral ink for references)."""
import json
import os

import numpy as np

import plotstyle as PS
import m_thresholds as TH

PS.apply()
plt = PS.plt
HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda n: json.load(open(os.path.join(HERE, 'results', n + '.json')))
m2, m4 = J('m2'), J('m4')
COL = {'reflect': PS.SERIES[0], 'Y': PS.SERIES[1], 'T24': PS.SERIES[2], 'W16r': PS.SERIES[3], 'W16': PS.SERIES[4], 'T8': PS.SERIES[5]}
NAME = {'reflect': 'reflect (scratch)', 'Y': 'Y junction', 'T24': 'taper, 24 rows (registered, mine)', 'T8': 'taper, 8 rows',
        'W16r': 'wide splice, 16 columns, rest-exact (post-hoc)', 'W16': 'wide splice, 16 columns (post-hoc)'}
QS = list(TH.Q_MASSLESS)


def big_kappa(rule, q=0.1):
    r = json.load(open(os.path.join(HERE, 'results', 'm2_runs', f'GEO2_c{TH.C_BIG:g}_q{q:g}_th0_golden_{rule}.json')))
    ref = json.load(open(os.path.join(HERE, 'results', 'm2_runs', f'GEO2_c0_q{q:g}_th0_golden_reflect.json')))
    return (r['L_tr'] - ref['L_tr'])/abs(r['head'])


BIG = {r: big_kappa(r) for r in ('reflect', 'Y', 'T24', 'W16r')}

# ------------------------------------------------------------------ figure 1: loss per radian
def logx(a, ticks):
    a.set_xscale('log')
    a.set_xticks(ticks)
    a.set_xticklabels([f'{t:g}' for t in ticks])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


import matplotlib
import matplotlib.ticker
fig, ax = plt.subplots(1, 3, figsize=(16, 5.0))
a = ax[0]
a.axhspan(*TH.CONJ_BAND, color=PS.GRID, zorder=0)
a.text(0.118, 2.35, "critic's conjecture: every rule stays between 0.3 and 2", color=PS.INK2, fontsize=8, va='center')
lab_dy = {'reflect': 7, 'Y': -8, 'T24': -9, 'W16r': 0}
for rule in ('reflect', 'Y', 'T24', 'W16r'):
    src = m2['massless'] if rule in ('reflect', 'Y', 'T24') else m2['posthoc']
    qq = [q for q in QS if q >= 0.2]
    y = [src[f'{rule}_{q}']['tr'] for q in qq]
    yb = BIG[rule]
    a.plot(qq + [0.1], y + [yb], '-', color=COL[rule], label=NAME[rule])
    a.plot(qq, y, 'o', color=COL[rule], ms=6, mec='white', mew=1)
    a.plot([0.1], [yb], 'o', color='white', ms=6, mec=COL[rule], mew=2)
    a.annotate(rule, (qq[0], y[0]), xytext=(8, lab_dy[rule]), textcoords='offset points', va='center', fontsize=8, color=PS.INK)
a.set_yscale('log'); logx(a, [0.1, 0.2, 0.4, 0.8])
a.set_xlim(0.085, 1.15); a.set_ylim(0.012, 3.2)
a.set_xlabel('wavenumber q (radians per cell); open marker: packet twice as wide'); a.set_ylabel('transport loss per radian of bend (cells per column start)')
a.set_title('Light across 47 column starts')
a.plot([], [], '-', color=COL['W16'], label=NAME['W16'] + ', middle panel')
a.legend(loc='lower right', fontsize=7)
a = ax[1]
sq = sorted({v['q'] for v in m2['scan'].values()})
for rule in ('reflect', 'T24', 'Y', 'W16r', 'W16'):
    y = [m2['scan'][f'{rule}_{q}']['sigma_tot'] for q in sq]
    a.plot(sq, y, '-o', color=COL[rule], label=NAME[rule], ms=6, mec='white', mew=1)
    a.annotate(rule, (sq[0], y[0]), xytext=(-8, 0), textcoords='offset points', va='center', ha='right', fontsize=8, color=PS.INK)
xx = np.array([0.025, 0.4])
a.plot(xx, 0.5*xx, '--', color=PS.INK2, lw=1)
a.text(0.21, 0.135, 'slope 1', color=PS.INK2, fontsize=8, rotation=27)
a.set_yscale('log'); logx(a, sq); a.set_xlim(0.0125, 0.5)
a.set_xlabel('wavenumber q (radians per cell)'); a.set_ylabel('cross-section of one column start (cells)')
a.set_title('One start, wave along the columns')
a = ax[2]
for rule in ('reflect', 'T24', 'Y', 'W16r', 'W16'):
    y = [m2['scan'][f'{rule}_{q}']['out_of_valley'] for q in sq]
    a.plot(sq, y, '-o', color=COL[rule], ms=6, mec='white', mew=1)
a.annotate('reflect, T24', (sq[0], 0.985), xytext=(-8, 0), textcoords='offset points', va='center', ha='right', fontsize=8, color=PS.INK)
a.annotate('Y', (sq[0], m2['scan'][f'Y_{sq[0]}']['out_of_valley']), xytext=(-8, 0), textcoords='offset points', va='center', ha='right', fontsize=8, color=PS.INK)
a.annotate('W16, W16r', (sq[0], 0.011), xytext=(-8, 8), textcoords='offset points', va='center', ha='right', fontsize=8, color=PS.INK)
logx(a, sq); a.set_xlim(0.0105, 0.5); a.set_ylim(-0.03, 1.03)
a.set_xlabel('wavenumber q (radians per cell)'); a.set_ylabel('share of the scattered part outside the long-wave valley')
a.set_title('Where it goes: the other Dirac valleys')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'tenflow_kappa.png'))
plt.close(fig)

# ------------------------------------------------------------------ figure 2: heading against the cell count
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for a, key, qs, ttl in ((ax[0], 'massless', QS, 'Massless packets'), (ax[1], 'massive', list(TH.Q_MASSIVE), 'Massive packets (coin angle 0.2)')):
    a.axhspan(1 - TH.M2_HEADING, 1 + TH.M2_HEADING, color=PS.GRID, zorder=0)
    for rule in ('reflect', 'Y', 'T8', 'T24'):
        y = [m2[key][f'{rule}_{q}']['hc'] for q in qs]
        a.plot(qs, y, '-o', color=COL[rule], label=NAME[rule], ms=6, mec='white', mew=1)
    a.set_xscale('log'); a.set_xlabel('wavenumber q (radians per cell)'); a.set_title(ttl)
    a.text(qs[0], 1 + TH.M2_HEADING + 0.008, 'plan: within 5% of the cell count', color=PS.INK2, fontsize=8, ha='right')
ax[0].set_ylabel('heading after the sector / cell-count prediction')
ax[0].annotate('packet only 0.57 wavelengths\nper sigma (resolution)', (0.1, m2['massless']['reflect_0.1']['hc']), xytext=(0.13, 0.75), fontsize=8, color=PS.INK2,
               arrowprops=dict(arrowstyle='-', color=PS.AXIS))
ax[1].legend(loc='lower right')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'tenflow_heading.png'))
plt.close(fig)

# ------------------------------------------------------------------ figure 3: signalling and insertion
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
a = ax[0]
pts = sorted([(u, t) for u, t in m4['signal_weak']] + [(r['U0'], r['tv_exp']) for r in m4['signal']])
U0, tv = [p[0] for p in pts], [p[1] for p in pts]
a.plot(U0, tv, '-o', color=PS.SERIES[0], ms=6, mec='white', mew=1, label='mesh set by the mean mass density')
a.plot([r['U0'] for r in m4['signal']], [max(r['tv_branch'], 1e-17) for r in m4['signal']], '-o', color=PS.SERIES[1], ms=6, mec='white', mew=1, label='mesh per branch (rounding level)')
a.plot(U0, [tv[0]*(u/U0[0])**2 for u in U0], '--', color=PS.INK2, lw=1)
a.text(U0[-2], tv[0]*(U0[-2]/U0[0])**2*4, 'slope 2', color=PS.INK2, fontsize=8, ha='right')
a.set_yscale('log'); logx(a, U0)
a.set_xlabel('depth of the potential U0'); a.set_ylabel("shift of Bob's distribution with Alice's choice (total variation)")
a.set_title('A mesh sourced by the mean mass signals; a mesh per branch does not')
a.legend(loc='center left')
a = ax[1]
d, dm = m4['insertion']['at rest'], m4['insertion'][[k for k in m4['insertion'] if k != 'at rest'][0]]
Ts = sorted(int(k) for k in d if k.isdigit())
a.plot(Ts, [abs(d[str(t)][0]) for t in Ts], '-o', color=PS.SERIES[0], ms=6, mec='white', mew=1, label='|energy change|, packet at rest')
a.plot(Ts, [abs(dm[str(t)][0]) for t in Ts], '-o', color=PS.SERIES[1], ms=6, mec='white', mew=1, label='|energy change|, packet moving')
a.plot(Ts, [abs(d[str(t)][1]) for t in Ts], '-o', color=PS.SERIES[2], ms=6, mec='white', mew=1, label='negative-band share, packet at rest')
a.axhline(d['empty'][0], color=PS.INK2, lw=1, ls='--')
a.text(1100, d['empty'][0]*1.6, 'sudden, empty cell', color=PS.INK2, fontsize=8, ha='right')
a.axhline(d['copy'][0], color=PS.INK2, lw=1, ls=':')
a.text(1100, d['copy'][0]*1.6, 'sudden, copy of the neighbour', color=PS.INK2, fontsize=8, ha='right')
a.set_xscale('log'); a.set_yscale('log')
a.set_xlabel('ticks taken to couple the new cell in'); a.set_ylabel('per unit density at the new cell (lattice units)')
a.set_title('Inserting a cell under a packet: sudden against slow')
a.legend(loc='lower left')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'tenflow_signal_insertion.png'))
plt.close(fig)
print('plots written')
