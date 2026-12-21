"""Plots for Plan S (static PNG; one colour per profile in every panel, fixed order; neutral ink for references and algebra)."""
import json
import os

import matplotlib
import matplotlib.ticker
import numpy as np

import plotstyle as PS
import s_prereg as PR

PS.apply()
plt = PS.plt
HERE = os.path.dirname(os.path.abspath(__file__))
s1 = json.load(open(os.path.join(HERE, 'results', 's1.json')))
ALG = json.load(open(os.path.join(HERE, 'results', 'prereg_algebra.json')))
COL = {'lin': PS.SERIES[0], 'cos': PS.SERIES[1], 'gauss': PS.SERIES[2], 'reflect': PS.SERIES[3]}
NAME = {'lin': 'linear ramp (kinks)', 'cos': 'raised cosine', 'gauss': 'Gaussian (sigma = L/10)', 'reflect': 'reflect (sharp start)'}
SI, SG, KAP = s1['sigma_inter'], s1['sigma_gamma'], s1['kappa']
LS = list(PR.LS)


def logx(a, ticks):
    a.set_xscale('log')
    a.set_xticks(ticks)
    a.set_xticklabels([f'{t:g}' for t in ticks])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def bound(a, x, va='bottom'):
    a.axhline(PR.BOUND, color=PS.INK2, lw=1.0, ls=(0, (4, 3)))
    a.text(x, PR.BOUND*(1.5 if va == 'bottom' else 0.65), 'Earth-heating bound 2.3e-6', color=PS.INK2, fontsize=8, va=va)


# ------------------------------------------------------------------ figure 1: against the splice length L
fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.0))
a = ax[0]
gm = s1['H1_ratio_q0.05']['gmean']
for p in ('lin', 'cos', 'gauss'):
    Ls = sorted(int(r.split('-')[2]) for r in ALG if r.startswith(f'S-{p}-'))
    y = [SI[f'S-{p}-{L}_0.05'] for L in Ls]
    a.plot(Ls, [gm*ALG[f'S-{p}-{L}']['D0'] for L in Ls], '-', color=COL[p], lw=1.0, alpha=0.6)
    a.plot(Ls, y, 'o', color=COL[p], ms=6, mec='white', mew=1, label=NAME[p])
a.plot([], [], '-', color=PS.INK2, lw=1.0, label=f'thin lines: {gm:.3f} x Fourier tail at the valley separation (algebra)')
a.set_yscale('log'); logx(a, LS)
a.set_ylim(1e-16, 3); a.set_xlim(3.3, 160)
bound(a, 3.6, va='top')
a.set_xlabel('splice length L (columns)'); a.set_ylabel('inter-valley cross-section (cells per column start)')
a.set_title('Conversion into other valleys, one start, q = 0.05')
a.legend(loc='lower left', fontsize=7)
a = ax[1]
for p in ('lin', 'cos', 'gauss'):
    y = [KAP[f'A_0.4_0_S-{p}-{L}']['tr'] for L in LS]
    yi = [KAP[f'A_0.4_0_S-{p}-{L}']['inter'] for L in LS]
    a.plot(LS, y, '-o', color=COL[p], ms=6, mec='white', mew=1, label=NAME[p])
    yi_pos = [(L, v) for L, v in zip(LS, yi) if v > 1e-7]
    a.plot([L for L, v in yi_pos], [v for L, v in yi_pos], 'o', color='white', ms=6, mec=COL[p], mew=1.8, ls='none')
a.plot(LS, [ALG[f'S-cos-{L}']['S1'] for L in LS], '-', color=PS.INK2, lw=1.0, label='single-passage loss S1 of the raised cosine (algebra)')
a.plot([], [], 'o', color='white', mec=PS.INK2, mew=1.8, label='open: inter-valley part only')
a.set_yscale('log'); logx(a, LS)
a.set_ylim(1e-7, 3); a.set_xlim(3.3, 160)
bound(a, 3.6, va='top')
a.set_xlabel('splice length L (columns)'); a.set_ylabel('loss per radian of bend')
a.set_title('Light across 47 starts, q = 0.4: total transport loss')
a.legend(loc='lower left', bbox_to_anchor=(0.0, 0.22), fontsize=7)
a = ax[2]
DS = ('1', '2', '4', '8')
shade = {'1': 1.0, '2': 0.75, '4': 0.5, '8': 0.3}
for d in DS:
    y = [max(ALG[f'S-cos-{L}']['hop'][d][1], 1e-12) for L in LS]
    a.plot(LS, y, '-o', color=COL['cos'], alpha=shade[d], ms=5, mec='white', mew=1)
    a.annotate(f'more than {d} cell' + ('s' if d != '1' else ''), (LS[-1], y[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8, color=PS.INK)
a.set_yscale('log'); logx(a, LS)
a.set_ylim(1e-7, 1); a.set_xlim(3.3, 420)
a.set_xlabel('splice length L (columns)'); a.set_ylabel('share of probability (worst input slot)')
a.set_title('Raised cosine: how far a hop can reach')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'splice_vs_length.png'))
plt.close(fig)

# ------------------------------------------------------------------ figure 2: against the wavenumber q
QS = [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125]
fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.0))
a = ax[0]
sel = [('reflect', 'reflect', '-'), ('S-lin-32', 'lin', '-'), ('S-cos-16', 'cos', '-'), ('S-cos-32', 'cos', '--'), ('S-gauss-16', 'gauss', '-'), ('S-gauss-24', 'gauss', '--')]
for r, p, ls in sel:
    qq = [q for q in QS if f'{r}_{q:g}' in SI]
    y = [SI[f'{r}_{q:g}'] for q in qq]
    a.plot(qq, y, ls, color=COL[p], marker='o', ms=5, mec='white', mew=1)
    a.annotate(r.replace('S-', '').replace('-', ' '), (qq[-1], y[-1]), xytext=(-6, 0), textcoords='offset points', va='center', ha='right', fontsize=8, color=PS.INK)
qg = np.array([0.0125, 0.4])
a.plot(qg, 3e-5*qg/0.4, '-', color=PS.INK2, lw=1.0)
a.text(0.016, 3.2e-7, 'slope 1', color=PS.INK2, fontsize=8, rotation=13)
a.set_yscale('log'); logx(a, QS[::-1])
a.set_xlim(0.004, 0.5); a.set_ylim(1e-10, 5)
bound(a, 0.0043, va='top')
a.set_xlabel('wavenumber q (radians per cell)'); a.set_ylabel('inter-valley cross-section (cells per column start)')
a.set_title('One start: conversion into other valleys')
a = ax[1]
sel = [('S-lin-8', 'lin', '-'), ('S-lin-32', 'lin', '--'), ('S-cos-8', 'cos', '-'), ('S-cos-16', 'cos', '--'), ('S-cos-64', 'cos', ':'), ('S-gauss-16', 'gauss', '-'), ('S-gauss-64', 'gauss', ':')]
for r, p, ls in sel:
    qq = [q for q in QS if f'{r}_{q:g}' in SG]
    y = [SG[f'{r}_{q:g}'] for q in qq]
    a.plot(qq, y, ls, color=COL[p], marker='o', ms=5, mec='white', mew=1, label=r.replace('S-', '').replace('-', ' '))
a.plot(qg, 0.2*qg, '-', color=PS.INK2, lw=1.0, label='0.2 q')
a.set_yscale('log'); logx(a, QS[::-1])
a.set_xlim(0.01, 0.5); a.set_ylim(1e-3, 0.2)
a.set_xlabel('wavenumber q (radians per cell)'); a.set_ylabel('intra-valley cross-section (cells per column start)')
a.set_title('One start: scattering inside the valley')
a.legend(loc='lower right', fontsize=7, ncol=2)
a = ax[2]
old = [0.50, 0.046, 0.033, 0.022]
a.plot([0.8, 0.4, 0.2, 0.1], old, '-', color=PS.INK2, lw=1.0, marker='s', ms=4, label='16 columns, earlier run (sim_tenflow W16r)')
for r, p, ls in (('S-lin-128', 'lin', '-'), ('S-cos-128', 'cos', '-'), ('S-gauss-128', 'gauss', '-'), ('S-cos-32', 'cos', '--')):
    pts = [(q, KAP.get(f'A_{q:g}_0_{r}') or KAP.get(f'B_{q:g}_0_{r}')) for q in (0.8, 0.4, 0.2, 0.1)]
    pts = [(q, k['tr']) for q, k in pts if k]
    a.plot([q for q, v in pts], [v for q, v in pts], ls, color=COL[p], marker='o', ms=6, mec='white', mew=1, label=r.replace('S-', '').replace('-', ' ') + ' columns')
k8 = s1['posthoc_longwave']['cos8_kappa_tr']
a.plot([0.4, 0.2, 0.1], k8, ':', color=COL['cos'], marker='o', ms=6, mec='white', mew=1, label='cos 8 columns (q = 0.1 point post-hoc)')
qg2 = np.array([0.1, 0.4])
a.plot(qg2, s1['posthoc_longwave']['coef_bend']*qg2, '-', color=PS.INK2, lw=1.0, alpha=0.6)
a.text(0.105, 0.052, f"{s1['posthoc_longwave']['coef_bend']:.2f} q", color=PS.INK2, fontsize=8)
a.set_yscale('log'); logx(a, [0.1, 0.2, 0.4, 0.8])
a.set_xlim(0.085, 0.95); a.set_ylim(1e-6, 1.5)
bound(a, 0.088)
a.set_xlabel('wavenumber q (radians per cell); q = 0.1 with the packet twice as wide'); a.set_ylabel('transport loss per radian of bend')
a.set_title('Light across 47 starts: total loss')
a.legend(loc='lower right', bbox_to_anchor=(1.0, 0.1), fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'splice_vs_wavenumber.png'))
plt.close(fig)

# ------------------------------------------------------------------ figure 3: massive packets
MS = s1['massive_scan']
fig, ax = plt.subplots(1, 2, figsize=(11.5, 5.0))
a = ax[0]
for r, p in (('S-lin-32', 'lin'), ('S-cos-8', 'cos'), ('S-cos-16', 'cos'), ('S-gauss-16', 'gauss')):
    for th, ls, mk in ((0.2, '-', 'o'), (0.1, '--', 's')):
        pts = sorted((v['v'], v['sigma_inter']) for k, v in MS.items() if k.startswith(f'{r}_{th:g}_'))
        a.plot([x for x, y in pts], [y for x, y in pts], ls, color=COL[p], marker=mk, ms=5, mec='white', mew=1)
        if th == 0.2:
            a.annotate(r.replace('S-', '').replace('-', ' '), pts[0], xytext=(-6, {'S-gauss-16': 6, 'S-cos-8': -6}.get(r, 0)), textcoords='offset points', va='center', ha='right',
                       fontsize=8, color=PS.INK)
a.plot([], [], '-o', color=PS.INK2, label='coin angle 0.2'); a.plot([], [], '--s', color=PS.INK2, label='coin angle 0.1 (half the mass)')
a.set_yscale('log'); a.set_xscale('log')
a.set_xticks([0.14, 0.27, 0.5]); a.set_xticklabels(['0.14', '0.27', '0.5']); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a.set_xlim(0.07, 0.6)
bound(a, 0.072)
a.set_xlabel('packet speed v/c'); a.set_ylabel('inter-valley cross-section (cells per column start)')
a.set_title('Massive packets, one start: conversion into other valleys')
a.legend(loc='upper left', fontsize=7)
a = ax[1]
rules = ['reflect', 'S-cos-8', 'S-cos-32', 'S-cos-128', 'S-gauss-32']
x = np.arange(len(rules))
ser = [('massless, q 0.4', 'A_0.4_0_', PS.SERIES[4], 'o'), ('massive, q 0.46 (v 0.70 c)', 'A_0.46_0.2_', PS.SERIES[5], 's'), ('massive, q 0.23 (v 0.45 c)', 'A_0.23_0.2_', PS.SERIES[6], 'D')]
for lab, pre, col, mk in ser:
    a.plot(x, [KAP[pre + r]['tr'] for r in rules], mk, color=col, ms=7, mec='white', mew=1, label=lab, ls='none')
a.set_yscale('log')
a.set_xticks(x); a.set_xticklabels([r.replace('S-', '').replace('-', ' ') for r in rules])
a.set_xlim(-0.5, len(rules) - 0.5); a.set_ylim(1e-3, 3)
a.set_ylabel('transport loss per radian of bend'); a.set_title('Across 47 starts: massive against massless')
a.legend(loc='upper right', fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'splice_massive.png'))
plt.close(fig)
print('plots written:', sorted(os.listdir(os.path.join(HERE, 'plots'))))
