"""Plots from results/*.json (no computation here).  -> plots/f1_pair.png, f1_placements.png, f2_threshold.png, f3_birth.png
Style: plotstyle.py (the shared categorical order; palette checked with the dataviz validator: no FAIL, contrast WARN -> every line is
labelled directly or in a legend, text stays in the ink colours)."""
import json, math, os
import numpy as np
import plotstyle as PS
from plotstyle import plt, SERIES, INK, INK2
from common import RES, HERE, E_PLANCK_EV, MP_EV

PS.apply()
PL = os.path.join(HERE, 'plots')
os.makedirs(PL, exist_ok=True)
J = lambda n: json.load(open(os.path.join(RES, n + '.json')))
MK = dict(marker='o', markersize=6, markeredgecolor='white', markeredgewidth=1.5, linewidth=2, solid_capstyle='round')


def endlabel(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords='offset points', va='center', ha='left', color=INK, fontsize=8)


# ------------------------------------------------------------------------------------------------ F1: (R - 1)/beta against the coin angle
f1 = J('f1_pair')
th = np.array(f1['thetas'])
fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
for ax, kind in zip(axs, ('wilson', 'twisted')):
    for i, (b, lab) in enumerate((('contact', 'plain contact'), ('contact@10', 'contact between the shifts'), ('S_16', 'truncated same-sign S_16'), ('Z_2', 'exact null vector Z_2'))):
        y = np.abs(np.array(f1['table'][f'{kind}|{b}|0.002']['dR'], float))
        ok = np.isfinite(y)
        ax.loglog(th[ok], y[ok], color=SERIES[i], label=lab, **MK)
    yc = np.abs(np.array(f1['table']['control|contact|0.002']['dR'], float))
    ax.loglog(th, yc, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), label='ungapped control tick')
    ax.set_title(f'{kind} gadget')
    ax.set_xlabel('coin angle th (nucleon: 2e-20 at a Planck tick)')
    ax.invert_xaxis()
axs[0].set_ylabel('|(R - 1) / beta|,  beta = 0.002')
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc='lower center', ncol=5, fontsize=8)
fig.suptitle('F1  Bound pair against free walker: only a bond with zero mixed-sign weight recovers universality as th falls', x=0.01, ha='left', fontsize=10, fontweight='bold')
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
fig.savefig(os.path.join(PL, 'f1_pair.png'))
plt.close(fig)

# ------------------------------------------------------------------------------------------------ F1: weight by placement
fw = J('f1_weights')
rows = fw['placements']['wilson']
fig, ax = plt.subplots(figsize=(7.6, 3.6))
x = [r['pos'] for r in rows]
ax.semilogy(x, [r['sym'] for r in rows], linestyle='none', color=SERIES[0], marker='o', markersize=7, markeredgecolor='white', markeredgewidth=1.5)
ax.set_xticks(x)
ax.set_xticklabels([f"{r['pos']}\n{r['after']}" for r in rows], fontsize=7.5)
ax.set_xlabel('contact placed after factor ... of the tick (9 = c1_pair.py)')
ax.set_ylabel('mixed-sign weight of ab + ba')
ax.set_ylim(5e-4, 1)
for r in rows:
    if r['sym'] < 0.01:
        ax.annotate(f"{r['sym']:.4f}", (r['pos'], r['sym']), xytext=(0, -12), textcoords='offset points', ha='center', color=INK, fontsize=8)
ax.annotate('Z_2 (two-walker vector, |r| <= 2): exactly 0 at th = 0, 6 th^2 above', (1, 7e-4), color=INK, fontsize=8, va='bottom')
ax.set_title('F1  No placement of the contact reaches zero (wilson gadget, th = 1e-3)')
fig.tight_layout()
fig.savefig(os.path.join(PL, 'f1_placements.png'))
plt.close(fig)

# ------------------------------------------------------------------------------------------------ F2: where a proton outruns soft light
f2 = J('f2_band')
alpha = f2['alpha']['twisted'][0]
tb = f2['bounds']['1e20 eV (plan)']['tick_proton']
E = np.logspace(17, 21, 200)
fig, ax = plt.subplots(figsize=(7.6, 4.2))
ax.loglog(E, 0.5*(MP_EV/E)**2, color=SERIES[0], linewidth=2)
ax.loglog(E, alpha*(E/(2*E_PLANCK_EV))**2, color=SERIES[1], linewidth=2)
ax.loglog(E, alpha*(E*tb/(2*E_PLANCK_EV))**2, color=SERIES[2], linewidth=2)
ax.annotate('mass term (m/E)^2 / 2: proton slower than c', (1.2e17, 0.5*(MP_EV/1.2e17)**2), xytext=(4, 8), textcoords='offset points', color=INK, fontsize=8)
ax.annotate('lattice term alpha k^2 at a Planck tick', (2.5e17, alpha*(2.5e17/(2*E_PLANCK_EV))**2), xytext=(8, -12), textcoords='offset points', color=INK, fontsize=8)
ax.annotate(f'alpha k^2 at a tick of {tb:.1e} t_Planck', (4e18, alpha*(4e18*tb/(2*E_PLANCK_EV))**2), xytext=(8, -12), textcoords='offset points', color=INK, fontsize=8)
Eth = f2['cosmic']['Planck tick']['Eth_twisted']
for xv, lab, yv, va in ((Eth, f'threshold {Eth:.2e} eV', 4e-17, 'top'), (2.44e20, 'Amaterasu\n2.44e20 eV', 2.2e-26, 'bottom')):
    ax.axvline(xv, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.annotate(lab, (xv, yv), xytext=(4, 0), textcoords='offset points', va=va, ha='left', color=INK2, fontsize=8)
ax.set_xlabel('proton energy (eV)')
ax.set_ylabel('contribution to v/c - 1 (magnitude)')
ax.set_ylim(1e-26, 1e-16)
ax.set_title('F2  Above the crossing a proton is faster than soft light (alpha = 0.149, either gadget)')
fig.tight_layout()
fig.savefig(os.path.join(PL, 'f2_threshold.png'))
plt.close(fig)

# ------------------------------------------------------------------------------------------------ F3: heat against ramp time, and against q
f3 = J('f3_ring')
m2 = J('f3_mesh2d')
T = [4, 16, 64, 256, 1024]
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.3))
ax = axs[0]
series = [('1D, registered ramp', [f3['cycle'][f'wilson|reg|h|{t}'][0] for t in T], T), ('1D, fractional cell', [f3['cycle'][f'wilson|frac|h|{t}'][0] for t in T], T)]
v2 = m2['frac']['levels']
if v2.get('built'):
    T2 = sorted(int(t) for t in v2['cycle'])
    series.append(('2D mesh, fractional cell', [v2['cycle'][str(t)]['h'] for t in T2], T2))
for i, (lab, y, tt) in enumerate(series):
    ax.loglog(tt, np.abs(y), color=SERIES[i], label=lab, **MK)
for yv, lab in ((f3['sudden']['wilson']['iso26']['h'][0], 'rule-26 split, sudden'), (f3['sudden']['wilson']['empty']['h'][0], 'empty, sudden')):
    ax.axhline(yv, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.annotate(f'{lab}: {yv:.2f}', (T[-1], yv), xytext=(0, 3), textcoords='offset points', ha='right', va='bottom', color=INK2, fontsize=8)
ax.set_xlabel('ramp time T (ticks)')
ax.set_ylabel('irreversible heat per density (closed cycle, matter at rest)')
ax.set_title('Heat against ramp time')
ax.legend(loc='lower left', fontsize=7.5)
ax = axs[1]
q = np.array(f3['q'][1:6])                                    # q = 0.393 left out: that wave is itself above the low band
qp = np.array(f3['cycle']['wilson|frac|h|1024'][1:6]) - f3['cycle']['wilson|frac|h|1024'][0]
ax.loglog(q, np.array(f3['sudden']['wilson']['copy']['x'][1:6]), color=SERIES[3], label='1D, copied slot, sudden (not an isometry)', **MK)
ax.loglog(q, qp, color=SERIES[1], label='1D, fractional cell, T = 1024 (q-part)', **MK)
ax.loglog(q, np.array(f3['ramp']['wilson|copy|reg|x|1024'][1:6]), color=SERIES[0], label='1D, copied slot, registered ramp T = 1024', **MK)
va = m2['frac']['angles']
if va.get('built'):
    q2 = sorted({float(k.split('|')[0]) for k in va['one_move'] if not k.startswith('0.0000')})
    ax.loglog(q2, [va['one_move'][f'{x:.4f}|1024']['h'] - va['one_move']['0.0000|1024']['h'] for x in q2], color=SERIES[2], label='2D mesh, fractional cell, T = 1024 (matter crossing the rows)', **MK)
ax.set_xlabel('momentum q of the matter (per cell)')
ax.set_ylabel('excess energy per density')
ax.set_title('Heat against the motion of the matter')
ax.legend(loc='upper left', fontsize=7.5)
fig.suptitle('F3  Born empty and linked in as a fractional cell: cold in 1D and at rest in 2D; splits and copies are not; 2D moving matter still hot', x=0.01, ha='left', fontsize=10, fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(PL, 'f3_birth.png'))
plt.close(fig)
print('plots written:', ', '.join(sorted(os.listdir(PL))))
