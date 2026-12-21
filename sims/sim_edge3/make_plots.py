"""Plots for the item D audit: plots/window_redrawn.png, plots/dephasing_margins.png."""
import json, os
import numpy as np
import plotstyle
from plotstyle import plt, SERIES, INK, INK2

plotstyle.apply()
HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, 'results', 'audit_map.npz'))
A = json.load(open(os.path.join(HERE, 'results', 'audit.json')))
lR, lL = d['lR'], d['lL']
sel = lR <= np.log10(52e-6) + 1e-9

# ---------------------------------------------------------------------------------------------- 1. the window
fig, ax = plt.subplots(figsize=(9.6, 6.2))
ax.contourf(lR, lL, d['left_new'].T.astype(float), levels=[0.5, 1.5], colors=[SERIES[2]], alpha=0.55)
ax.plot(lR[sel], d['G_lo'][sel], color=INK, lw=1.6)
ax.annotate('lower edge of the window (black): LISA Pathfinder\nalready caps the record\'s gravity noise', xy=(-9.5, d['G_lo'][4]), xytext=(-9.9, -24.5),
            fontsize=8, color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
ax.text(-5.15, -19.5, 'still allowed\n(%.1f square decades,\nunchanged)' % A['window']['area_after_noise'], fontsize=9, color=INK, ha='center')
lines = [('Overstreet', SERIES[0], 'Rb-87, 25 cm, phase-resolved (2022)'), ('Kovachy', SERIES[1], 'Rb-87 fountain, 54 cm (2015)'),
         ('NaCluster', SERIES[3], '170 kDa sodium clusters (2026)'), ('Cat16ug', SERIES[6], '16 ug cat state (2023), over-estimate')]
for key, col, lab in lines:
    y = d[f'lmin_{key}']
    ax.plot(lR[sel], y[sel], color=col, lw=2, label=lab + ': excluded below this line')
ax.plot(lR[sel], d['lmin_BMV'][sel], color=SERIES[7], lw=2, ls='--', label='1e-14 kg, 250 um, 2.5 s (proposal): if fringes were seen, excluded below this line ...')
ax.plot(lR[sel], d['lmax_BMV'][sel], color=SERIES[7], lw=2, ls=':', label='... and above this one (back-action): nothing would be left')
ax.set_xlim(lR[0], -4.0); ax.set_ylim(-64, -8)
ax.set_xlabel('log10 blur length R0 [m]'); ax.set_ylabel('log10 collapse-rate equivalent, lambda [1/s]')
ax.set_title('Regime G window with gravity-noise dephasing added: no experiment done so far reaches it')
ax.legend(loc='lower left', fontsize=7.8)
ax.text(0.99, 0.985, 'new channel: Gamma = G^2 m0^2 m^2 dx h / (16 sqrt(pi) hbar^2 R0^3 lambda)\nlimits from it are LOWER limits on lambda; all lie 12 decades or more under the edge',
        transform=ax.transAxes, ha='right', va='top', fontsize=8, color=INK2)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'window_redrawn.png'))
print('plots/window_redrawn.png')

# ---------------------------------------------------------------------------------------------- 2. margins
E = A['experiments']
order = sorted(E, key=lambda k: E[k]['noise_exp_edge']/E[k]['crit'])
fig, ax = plt.subplots(figsize=(9.6, 4.6))
ys = np.arange(len(order))
vals = [np.log10(E[k]['noise_exp_edge']/E[k]['crit']) for k in order]
cols = [SERIES[0] if E[k]['done'] else SERIES[7] for k in order]
for y, v, c in zip(ys, vals, cols):
    ax.plot([-26, v], [y, y], color=c, lw=3, solid_capstyle='round')
    ax.plot([v], [y], 'o', color=c, ms=8, mec='white', mew=1.5)
    ax.text(v + 0.5, y, f'{v:+.1f}', va='center', fontsize=8.5, color=INK)
ax.axvline(0, color=INK, lw=1.2)
ax.text(0.25, -0.45, 'binds to the\nright of 0', fontsize=8, color=INK, va='bottom')
ax.set_yticks(ys); ax.set_yticklabels([E[k]['name'] for k in order], fontsize=8)
ax.set_xlim(-26, 8); ax.set_ylim(-0.6, len(order) - 0.4)
ax.set_xlabel('log10 (largest gravity-noise exponent anywhere in the window / largest exponent the result allows)')
ax.set_title('How far each coherence result is from seeing the record\'s gravity noise')
ax.plot([], [], 'o', color=SERIES[0], label='done'); ax.plot([], [], 'o', color=SERIES[7], label='proposal')
ax.legend(loc='center right')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'dephasing_margins.png'))
print('plots/dephasing_margins.png')
