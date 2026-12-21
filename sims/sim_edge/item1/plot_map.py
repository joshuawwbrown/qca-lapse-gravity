"""Plots for item 1: plots/item1_exclusion_map.png (two panels: regime P, regime G)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, ROOT)
import plotstyle
from plotstyle import plt, SERIES, INK, INK2
plotstyle.apply()
d = np.load(os.path.join(ROOT, 'results', 'item1_map.npz'))
lR = d['lR']
names = ['31 GeV photon of GRB 090510 late', 'MeV pulses of GRB 090510 smeared', 'z = 7.08 quasar no longer a point source', 'CMB spectrum distorted (FIRAS)']
fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.6))
for ax, reg, ylab, ttl in ((axs[0], 'P', 'informative burns per nucleon per second, s1 [1/s]', 'Regime P (burns only where energy is)'),
                           (axs[1], 'G', 'collapse-rate equivalent, lambda [1/s]', 'Regime G (vacuum floor dominates)')):
    lr = d[f'{reg}_lr']; ext = [lR[0], lR[-1], lr[0], lr[-1]]
    # what is left: filled; Plan D window: outline; each photon data set: its own boundary line (lowest excluded rate)
    left = d[f'{reg}_left'].T
    ax.contourf(lR, lr, left, levels=[0.5, 1.5], colors=[SERIES[2]], alpha=0.55)
    if reg == 'P':
        ax.contourf(lR, lr, d['P_left2'].T - left, levels=[0.5, 1.5], colors=[SERIES[2]], alpha=0.25)
        ax.plot(lR, d['P_lo2'], color=INK2, lw=1.2, ls=':')
        ax.text(-9.9, d['P_lo2'][0] - 0.75, 'weaker lower edge (noise from the other test mass only)', fontsize=7.5, color=INK2)
    sel = lR <= np.log10(5.2e-5)
    ax.plot(lR[sel], d[f'{reg}_lo'][sel], color=INK, lw=1.4); ax.plot(lR[sel], d[f'{reg}_hi'][sel], color=INK, lw=1.4)
    ax.plot([lR[sel][-1]]*2, [d[f'{reg}_lo'][sel][-1], d[f'{reg}_hi'][sel][-1]], color=INK, lw=1.4)
    ax.text(-4.45, d[f'{reg}_lo'][sel][-1] + (0.5 if reg == 'P' else 1.2), 'Plan D window (black outline)', fontsize=8, color=INK, ha='right', va='bottom')
    for n, nm in enumerate(names):
        m = d[f'{reg}_ex{n}']
        first = np.array([lr[np.argmax(row > 0.5)] if row.max() > 0.5 else np.nan for row in m])
        ax.plot(lR, first, color=SERIES[(0, 1, 3, 6)[n]], lw=2, label=nm + ' above this line')
    ax.set_xlim(lR[0], lR[-1]); ax.set_ylim(lr[0], lr[-1])
    ax.set_xlabel('log10 blur length R0 [m]'); ax.set_ylabel('log10 ' + ylab); ax.set_title(ttl)
axs[0].text(0.98, 0.03, 'green: still allowed (pale: only with the weaker lower edge)', transform=axs[0].transAxes, ha='right', fontsize=8, color=INK2)
axs[1].text(0.98, 0.03, 'green: still allowed', transform=axs[1].transAxes, ha='right', fontsize=8, color=INK2)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, fontsize=8.5)
fig.suptitle('Photon burns: what distant light leaves of the Plan D window', x=0.01, ha='left', fontsize=11, fontweight='bold')
fig.tight_layout(rect=[0, 0.09, 1, 0.96])
os.makedirs(os.path.join(ROOT, 'plots'), exist_ok=True)
fig.savefig(os.path.join(ROOT, 'plots', 'item1_exclusion_map.png'))
print('plots/item1_exclusion_map.png')
