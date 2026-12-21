"""Plan F plots from results/f1.json: plots/floor_valleys_vs_q.png, plots/floor_by_rule.png, plots/floor_bending_angle.png"""
import json, os
import numpy as np
import plotstyle as ps
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, 'results', 'f1.json')))
ps.apply()
BOUND = 2.3e-6

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, rule in zip(axs, ('S-cos-12', 'S-cos-16')):
    A = d['A'][rule]
    q = np.array([r['q'] for r in A])
    for key, lab, c in (('sigma_G', 'same valley (G)', ps.SERIES[0]), ('sigma_H', 'valleys H (flux 1/4)', ps.SERIES[1]), ('sigma_X', 'valleys X, M (flux 1/2)', ps.SERIES[2]), ('sigma_Y', 'valley Y', ps.SERIES[4])):
        y = np.array([r[key] for r in A])
        ax.loglog(q[y > 1e-16], y[y > 1e-16], 'o-', color=c, label=lab)
    ax.loglog(q, q/4, '--', color=ps.INK2, lw=1, label='analytic q/4')
    l = d['A_last_decade'][rule]
    ax.loglog(q, l['cH']*np.sqrt(q), ':', color=ps.INK2, lw=1, label='fit c_H q^(1/2)')
    ax.axhline(BOUND, color=ps.SERIES[7], lw=1)
    ax.text(q.min(), BOUND*1.3, 'bound 2.3e-6', color=ps.SERIES[7], fontsize=8)
    ax.set_title(f'{rule}: loss per start, wave along the columns')
    ax.set_xlabel('wavenumber q (radians per cell)')
    ax.set_ylim(1e-16, 1)
axs[0].set_ylabel('cross-section (cells per start)')
axs[0].legend(loc='lower right')
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'plots', 'floor_valleys_vs_q.png')); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for i, (rule, A) in enumerate(d['A'].items()):
    q = np.array([r['q'] for r in A])
    axs[0].loglog(q, [r['sigma_X'] for r in A], 'o-', color=ps.SERIES[i], label=rule)
    axs[1].loglog(q, [r['sigma_H'] + r['sigma_X'] for r in A], 'o-', color=ps.SERIES[i], label=rule)
for ax, t in zip(axs, ('valleys X, M: a floor that does not fall with q', 'all other valleys reached along the row (H + X + M)')):
    ax.axhline(BOUND, color=ps.SERIES[7], lw=1)
    ax.set_title(t); ax.set_xlabel('wavenumber q (radians per cell)')
axs[0].set_ylabel('cross-section (cells per start)'); axs[0].legend(ncol=2, loc='center left')
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'plots', 'floor_by_rule.png')); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
groups = {}
for r in d['C']:
    groups.setdefault((r['rule'], r['M'], round(r['q'], 5)), []).append(r)
phi = np.linspace(0, 90, 91)
axs[0].plot(phi, 0*phi + 0.25, '--', color=ps.INK2, lw=1, label='analytic 1/4')
axs[0].plot(phi, 0.25 + 0.5*np.sin(np.radians(phi))**2, ':', color=ps.INK2, lw=1, label='rival 1/4 + sin²(phi)/2')
for i, (k, rs) in enumerate(sorted(groups.items())):
    rs = sorted(rs, key=lambda r: r['phi'])
    lab = f'{k[0]}, M {k[1]:.0f}, q {k[2]:.4f}'
    axs[0].plot([r['phi'] for r in rs], [r['sigma_G_tr']/r['q'] for r in rs], 'o-', color=ps.SERIES[i], label=lab)
    axs[1].semilogy([r['phi'] for r in rs], [r['sigma_X'] for r in rs], 'o-', color=ps.SERIES[i], label=lab)
axs[0].set_title('same-valley transport loss / q against incidence angle'); axs[0].set_xlabel('angle from the columns (degrees; 90 = across the columns)'); axs[0].set_ylim(0, 0.8); axs[0].legend(fontsize=7)
axs[1].set_title('X, M floor against incidence angle'); axs[1].set_xlabel('angle from the columns (degrees)'); axs[1].set_ylabel('cells per start')
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'plots', 'floor_bending_angle.png')); plt.close(fig)
print('plots written')
