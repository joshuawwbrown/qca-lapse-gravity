"""Plots for items 0, 2, 3, 4 (item 1: item1/plot_map.py).  Reads results/, writes plots/."""
import json, os
import numpy as np
import plotstyle
from plotstyle import plt, SERIES, INK, INK2
plotstyle.apply()
R = lambda f: os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', f)
P = lambda f: os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots', f)

# ------------------------------------------------------------------ item 0
d0 = json.load(open(R('item0.json')))
names = list(d0['A']['variants'].keys())
short = ['matter only', 'shape stress only (+)', 'shape stress only (-)', 'full field stress-energy', 'Newtonian field energy']
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
y = np.arange(len(names))[::-1]
axs[0].axvline(1.0, color=INK2, lw=1); axs[0].text(1.004, len(names) - 0.55, 'observed: 1 within 1e-4', fontsize=8, color=INK2)
axs[0].scatter([d0['A']['variants'][n]['beta'] for n in names], y, s=70, facecolors='none', edgecolors=INK2, linewidths=1.5, label='on paper (pre-registered)')
axs[0].scatter([d0['B'][n]['beta_fit'] for n in names], y, s=22, color=SERIES[0], label='measured on the radial solve', zorder=3)
for n, yy in zip(names, y):
    axs[0].text(d0['B'][n]['beta_fit'], yy + 0.22, f"{d0['B'][n]['beta_fit']:.3f}", ha='center', fontsize=8)
axs[0].set_yticks(y); axs[0].set_yticklabels(short); axs[0].set_xlabel('beta'); axs[0].set_title('Nonlinearity of gravity (beta)'); axs[0].legend(loc='lower right')
axs[0].set_ylim(-0.6, len(names) - 0.3)
axs[1].axvline(0.0, color=INK2, lw=1)
axs[1].scatter([d0['A']['variants'][n]['zeta2'] for n in names], y, s=70, facecolors='none', edgecolors=INK2, linewidths=1.5, label='on paper')
meas = [d0['C_periastron'][n][2]['minus_base']*3/0.25 - (1 - d0['A']['variants'][n]['beta'])/0.25 for n in names]     # from the equal-mass advance
axs[1].scatter(meas, y, s=22, color=SERIES[1], label='from the equal-mass periastron advance', zorder=3)
axs[1].set_xlabel('zeta2 (0 = momentum conserved)'); axs[1].set_title('Momentum conservation (zeta2)'); axs[1].legend(loc='lower right')
fig.tight_layout(); fig.savefig(P('item0_beta_zeta2.png')); plt.close(fig)

# ------------------------------------------------------------------ item 2
d2 = json.load(open(R('item2.json'))); nz = np.load(R('item2_nearzone.npz'))
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
th = np.unwrap(nz['thin_theta'])/np.pi
K, F, XF = nz['thin_K'], nz['thin_F'], nz['thin_XF']
pl = lambda M: 0.5*(M[:, 0, 0] - M[:, 1, 1])
sc = np.abs(pl(K + XF)).max()
ax = axs[0]
ax.plot(th, pl(K + XF)/sc, color=INK, lw=3.5, alpha=0.35, label='needed: (1/2) d2I/dt2')
ax.plot(th, pl(K)/sc, color=SERIES[0], label='matter only')
ax.plot(th, pl(K + F)/sc, color=SERIES[2], label='matter + field stress (plan V2)')
ax.plot(th, pl(K - F)/sc, color=SERIES[1], label='matter - field stress (wrong sign)')
ax.set_xlabel('orbital angle / pi'); ax.set_ylabel('plus part of the shape-tally source (scaled)'); ax.set_title('Near zone, lattice field: what feeds the shape tallies'); ax.legend(loc='upper center', ncol=2)
ax.set_ylim(-1.15, 1.6)
ax = axs[1]
cases = [('plan V2: + field stress, thin lumps', 'matter + field stress\n(W/d = 0.06)', 1 - 3*0.06**2, SERIES[2]), ('+ field stress, fat rigid lumps', 'matter + field stress\nfat rigid lumps (W/d = 0.15)', 1 - 3*0.15**2, SERIES[3]),
         ('matter only', 'matter only', 0.5, SERIES[0]), ('wrong sign', 'wrong sign', 0.0, SERIES[1])]
yy = np.arange(len(cases))[::-1]
ax.axvspan(0.97, 1.03, color=INK2, alpha=0.12); ax.text(1.0, len(cases) - 0.45, 'pass band', ha='center', fontsize=8, color=INK2)
for (key, lab, pred, col), y_ in zip(cases, yy):
    vals = [d2['far'][key][dn]['amp0'] for dn in d2['far'][key]]
    ax.scatter([pred], [y_], s=110, facecolors='none', edgecolors=INK2, linewidths=1.5, zorder=2)
    ax.scatter(vals, [y_]*len(vals), s=24, color=col, zorder=3)
    ax.text(max(vals) + 0.04, y_, f"{min(vals):.3f} - {max(vals):.3f}", va='center', fontsize=8)
ax.scatter([], [], s=110, facecolors='none', edgecolors=INK2, linewidths=1.5, label='pre-registered value'); ax.scatter([], [], s=24, color=INK2, label='measured, three viewing directions')
ax.set_yticks(yy); ax.set_yticklabels([c[1] for c in cases]); ax.set_xlim(-0.05, 1.25); ax.set_ylim(-0.6, len(cases) - 0.2)
ax.set_xlabel('far-field tensor amplitude / quadrupole formula (speed -> 0)'); ax.set_title('Far field'); ax.legend(loc='lower right')
fig.tight_layout(); fig.savefig(P('item2_binary_source.png')); plt.close(fig)

# ------------------------------------------------------------------ item 3
c3 = np.load(R('item3_curves.npz'), allow_pickle=True); s3 = np.load(R('item3_static.npz'), allow_pickle=True)
names3 = list(c3['names'])
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4))
ax = axs[0]
a = np.geomspace(1, 10, 50)
show = [(next(i for i, n in enumerate(names3) if n.startswith('rule | shared current, tally thinned') and 'current' in n.split('|')[2]), 'rule: source = density - schedule', SERIES[2]),
        (next(i for i, n in enumerate(names3) if n.startswith('double counted')), 'double counted', SERIES[1]),
        (next(i for i, n in enumerate(names3) if n.startswith('density-driven')), 'density-driven creation alone', SERIES[0]),
        (next(i for i, n in enumerate(names3) if n.startswith('rule | copy everything') and 'tally gradient' in n), 'rule, all copied, pull read from the tally', SERIES[6]),
        (next(i for i, n in enumerate(names3) if n.startswith('rule | shared current, copied tally') and 'tally gradient' in n), 'rule, shared current + copied tally, pull from tally', SERIES[3])]
ax.plot(a, 0.6*a + 0.4*a**-1.5, color=INK, lw=4, alpha=0.3, label='linear theory (growing + decaying)')
for i, lab, col in show:
    c = c3[f'c{i}']; ax.plot(c[0], np.abs(c[1])/abs(c[1][0]), color=col, label=lab)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(0.02, 40); ax.set_xlabel('scale factor a'); ax.set_ylabel('|density contrast| / starting value')
ax.set_title('One lump in a universe that grows by creation'); ax.legend(loc='upper left', fontsize=7.5)
ax = axs[1]
cols = [SERIES[6], SERIES[3], SERIES[2], SERIES[4]]
for i, n in enumerate(s3['names']):
    c = s3[f's{i}']; ax.plot(c[0], c[2], color=cols[i], label=str(n))
ax.plot(s3['s0'][0], s3['s0'][1], color=INK, lw=4, alpha=0.3, label='pull read from the current (any rule)')
ax.set_xlabel('scale factor a (surroundings grow, body does not)'); ax.set_ylabel('field strength of a bound body x r^2 / M'); ax.set_title('What a newborn cell inherits: tally of a bound body')
ax.legend(loc='upper left', fontsize=7.5); ax.set_ylim(-0.2, 2.6)
fig.tight_layout(); fig.savefig(P('item3_growth_and_inheritance.png')); plt.close(fig)

# ------------------------------------------------------------------ item 4
d4 = json.load(open(R('item4_tests.json')))['data']
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axs[0]
g = d4['gravity']; labs = ['on a static body', 'test photon,\nparallel', 'test photon,\nacross', 'test photon,\nantiparallel']; pred = [2, 0, 1, 4]; got = [g['ratio_static'], g['par'], g['perp'], g['anti']]
x = np.arange(4)
ax.bar(x, got, width=0.5, color=SERIES[0], label='mean of the burn record (exact)')
ax.scatter(x, pred, s=120, facecolors='none', edgecolors=INK, linewidths=1.6, zorder=3, label='needed')
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8); ax.set_ylabel('pull of a photon / pull of dust of the same energy'); ax.set_title('Light as a source of gravity'); ax.legend(loc='upper left')
ax = axs[1]
ns = d4['nosig_exact']; items = [('burn rule, one-cell kernel + kicks', ns['one-cell kernel, kick 0.5']['tv'], SERIES[2]), ('burn rule, blur kernel', ns['blur kernel, no kick']['tv'], SERIES[2]),
                                 ('burn rule, floor-dominated', ns['floor']['tv'], SERIES[2]), ('no amplitude update', d4['nosig_ablations']['noupdate_tv'], SERIES[1]), ('mean-share sourcing', d4['nosig_ablations']['meanshare_tv'], SERIES[1])]
yy = np.arange(len(items))[::-1]
ax.axvline(1e-9, color=INK2, lw=1); ax.text(1.5e-9, len(items) - 0.5, 'limit 1e-9', fontsize=8, color=INK2)
for (lab, v, col), y_ in zip(items, yy):
    ax.scatter([max(v, 1e-18)], [y_], s=45, color=col, zorder=3); ax.text(max(v, 1e-18)*3, y_ + 0.18, f'{v:.1e}', fontsize=8)
ax.set_xscale('log'); ax.set_xlim(1e-19, 30); ax.set_yticks(yy); ax.set_yticklabels([i[0] for i in items], fontsize=8); ax.set_ylim(-0.6, len(items) - 0.2)
ax.set_xlabel("shift of Bob's statistics when Alice acts (total variation)"); ax.set_title('No signalling')
ax = axs[2]
it = d4['interference']; pts = [(v['V_ref'], v['V']) for k, v in it.items() if isinstance(v, dict) and 'V_ref' in v] + [(v['V_ref'], v['V']) for v in it['blur'].values()]
ax.plot([0, 1], [0, 1], color=INK2, lw=1)
ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=40, color=SERIES[0], label='exact enumeration', zorder=3)
sm = it['sampled']
ax.errorbar([v['V_ref'] for v in sm.values()], [v['V'] for v in sm.values()], yerr=[4*v['sV'] for v in sm.values()], fmt='o', color=SERIES[1], ms=5, label='sampled, 16 ticks (bars: 4 sigma)')
ax.scatter([1.0], [it['ablation']['V']], s=60, marker='x', color=SERIES[7], label='no update (record still tells the arms apart)')
ax.scatter([it['floor']['V_E'], it['floor']['V_2E']], [it['floor']['V_E'], it['floor']['V_2E']], s=40, color=SERIES[3], label='floor-dominated, E and 2E', zorder=3)
ax.set_xlabel('fringe visibility predicted from the back-action'); ax.set_ylabel('fringe visibility in the engine'); ax.set_title('Fringes drop by the predicted back-action'); ax.legend(loc='upper left', fontsize=7.5)
ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.25)
fig.tight_layout(); fig.savefig(P('item4_photon_burns.png')); plt.close(fig)
print('plots written:', sorted(os.listdir(os.path.dirname(P('x')))))
