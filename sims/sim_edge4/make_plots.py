"""Plots for Plan G from results/*.json (no simulation here)."""
import json
import os

import numpy as np

import plotstyle
from plotstyle import plt, SERIES, INK2

plotstyle.apply()
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
J = lambda n: json.load(open(os.path.join(R, n)))

# ---------------------------------------------------------------- item 9
d = J('item9.json')
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
Ts = ['0.5', '0.6', '0.8']
x = np.arange(3)
ax[0].bar(x - 0.2, [d['t91'][T]['dist'].get('DE+DN', 0) for T in Ts], 0.4, label='engine, occupation numbers')
ax[0].plot(x - 0.2, [(2*float(T) - 1)**2 for T in Ts], 'o', color=INK2, label='permanent (2T-1)^2')
ax[0].bar(x[:2] + 0.2, [0.0, d['t95']['delete_0.6']['dist'].get('DE+DN', 0)], 0.4, label="cap 'delete' (T = 0.5: norm 0)")
ax[0].set_xticks(x, [f'T = {T}' for T in Ts]); ax[0].set_ylabel('P(one photon per port)'); ax[0].set_title('Hong-Ou-Mandel coincidence'); ax[0].legend()
lab = ['1,1,1', '3,0,0', '0,3,0', '0,0,3', 'any 2+1']
ax[1].bar(np.arange(5), [d['t92']['p111']] + d['t92']['p300'] + [d['t92']['p210']], 0.5, label='bosons (engine)')
ax[1].plot(np.arange(5), [1/3, 2/9, 2/9, 2/9, 0], 'o', color=INK2, label='permanent')
ax[1].plot([0], [d['t93']['three at the tritter']['dist']['PE+PN+PW']], 's', color=SERIES[1], label='fermions (engine), determinant = 1')
ax[1].set_xticks(np.arange(5), lab); ax[1].set_title('Tritter, three particles in'); ax[1].set_ylabel('probability'); ax[1].legend()
ws = [1, 2, 3]
ax[2].plot(ws, [d['t95']['hold_w1_HOM T = 0.6']['norm_dev'], d['t95']['w2_T0.6']['hold_norm_dev'], d['t95']['w3_T0.6']['hold_norm_dev']], 'o-', label="cap 'hold': |norm^2 - 1|")
ax[2].plot(ws, [d['t95']['hold_w1_HOM T = 0.6']['maxdiff'], d['t95']['w2_T0.6']['hold_maxdiff'], d['t95']['w3_T0.6']['hold_maxdiff']], 's-', label="cap 'hold': largest probability error")
ax[2].plot(ws, [d['t91']['0.6']['norm_dev'], d['t95']['w2_T0.6']['off_norm_dev'], d['t95']['w3_T0.6']['off_norm_dev']], '^-', label='no cap: |norm^2 - 1|')
ax[2].axhline(0.05, color=INK2, ls=':', lw=1); ax[2].set_yscale('symlog', linthresh=1e-15); ax[2].set_xticks(ws)
ax[2].set_xlabel('packet length (ticks)'); ax[2].set_title('Cap against packet length, T = 0.6'); ax[2].legend()
fig.tight_layout(); fig.savefig(os.path.join(P, 'item9_statistics_and_caps.png')); plt.close(fig)

# ---------------------------------------------------------------- shared + 5a
s, a = J('item5_shared.json'), J('item5a.json')
cur = np.load(os.path.join(R, 'item5a_curves.npz'))
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
pats = ['no skipped tick', 'cell (9,6) skips one tick (t = 2)', 'cell (9,6) skips six ticks (t = 1..6)']
angs = ['0', '22.5', '45']
for i, hop in enumerate(('merge', 'queue')):
    for j, pn in enumerate(pats[1:]):
        ax[0].plot([0, 22.5, 45], [s[hop]['table'][f'{pn} | {an}'] for an in angs], 'o-' if hop == 'merge' else 's--', color=SERIES[i], alpha=1 - 0.4*j,
                   label=f"{hop}: {'one' if j == 0 else 'six'} skipped tick{'s' if j else ''}")
ax[0].set_xlabel("Bob's analyser angle (deg)"); ax[0].set_ylabel('Bob P(+)'); ax[0].set_title("A far cell skips ticks: Bob's statistics"); ax[0].legend()
for i, rule in enumerate(('iso', 'isovol', 'copy', 'posshare')):
    c = cur[rule]
    ax[1].plot(c[:, 0], c[:, 2], color=SERIES[i], label={'iso': 'isometry, fixed', 'isovol': 'isometry, volume-aware', 'copy': 'copy', 'posshare': 'positive share'}[rule])
ax[1].set_yscale('log'); ax[1].set_xlabel('tick (ring grows 256 -> 2048 cells)'); ax[1].set_ylabel('light norm^2'); ax[1].set_title('Photon number through 1792 births'); ax[1].legend()
names = list(a['bell'])
ax[2].barh(np.arange(len(names)), [a['bell'][n]['p'][0] for n in names], color=[SERIES[0] if 'isometric' in n or 'no births' in n else SERIES[1] for n in names])
ax[2].axvline(0.5, color=INK2, ls=':'); ax[2].set_yticks(np.arange(len(names)), [n[:44] for n in names], fontsize=6); ax[2].set_xlabel('Bob P(H) at 0 deg')
ax[2].set_title("Births in Alice's arm only"); ax[2].invert_yaxis()
fig.tight_layout(); fig.savefig(os.path.join(P, 'item5a_births_and_clocks.png')); plt.close(fig)

# ---------------------------------------------------------------- 5b
b = J('item5b.json')
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
nt = b['ntets']
for k, sn in enumerate(('independent phases', 'one long wave')):
    for i, vn in enumerate(('A inherited phase', 'B second child +0.618', 'C reset at birth', 'D halved phases')):
        t = b['table'][f'{sn} | {vn}']
        ax[k].plot(nt, t['rms'], 'o-', color=SERIES[i], label=vn)
        ax[k].plot(nt, t['max'], ':', color=SERIES[i], lw=1)
    ax[k].plot(nt, 0.2*np.array(nt, float)**-0.5, color=INK2, lw=1, ls='--', label='slope -1/2')
    ax[k].set_xscale('log'); ax[k].set_yscale('log'); ax[k].set_xlabel('lineages per block'); ax[k].set_title(f'Count contrast by block size: {sn}')
ax[0].set_ylabel('cv of cells per block (rms over a period; dotted: max)'); ax[0].legend()
for i, vn in enumerate(('A inherited phase', 'B second child +0.618', 'C reset at birth', 'D halved phases')):
    t = b['table'][f'one long wave | {vn}']
    ax[2].plot(t['fine_u'], np.array(t['fine'])[:, -1] + 1e-7, color=SERIES[i], label=vn)
ax[2].set_yscale('log'); ax[2].set_xlabel('generation time u'); ax[2].set_ylabel('cv, largest blocks'); ax[2].set_title('One long wave: contrast through a period')
fig.tight_layout(); fig.savefig(os.path.join(P, 'item5b_evenness.png')); plt.close(fig)

# ---------------------------------------------------------------- item 8
g = J('item8.json')
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ths = [float(k) for k in g['a']]
ax[0].loglog(ths, [abs(g['a'][k]['rel']) for k in g['a']], 'o-', label='|sim / lattice eikonal - 1|')
ax[0].loglog(ths, [abs(g['a'][k]['std_rel']) for k in g['a']], 's-', label='|sim / (kappa g T^2) - 1|')
ax[0].loglog(ths, [t*t/3 for t in ths], ':', color=INK2, label='theta^2 / 3')
ax[0].axhline(1e-3, color=INK2, lw=1, ls='--'); ax[0].set_xlabel('mixing angle theta0 (mass per tick)'); ax[0].set_title('Rule (a): gravity phase error'); ax[0].legend()
lg = np.array(g['b']['norm_log'])
ax[1].semilogy(50*np.arange(1, len(lg) + 1), lg, label='(b) whole ticks, merged: norm^2')
ax[1].axhline(1.0, color=INK2, lw=1, ls=':'); ax[1].set_xlabel('tick'); ax[1].set_title('Rule (b): norm is not conserved'); ax[1].legend()
labels = ['(a) fractional', '(b2) whole ticks,\nunitary', '(c) random\nfunding', 'burns R0 = 3\n(vs no burns)']
vis = [g['a']['0.05']['vis'], g['b2']['vis'], g['c']['vis'], float(np.exp(-g['dm']['blurred kernel, R0 = 3 cells']['meas']))]
pred = [None, None, float(np.exp(-g['c']['pred'])), float(np.exp(-g['dm']['blurred kernel, R0 = 3 cells']['pred']))]
ax[2].bar(np.arange(4), vis, 0.5, label='measured')
ax[2].plot([i for i, p in enumerate(pred) if p is not None], [p for p in pred if p is not None], 'o', color=INK2, label='predicted')
ax[2].set_xticks(np.arange(4), labels, fontsize=7); ax[2].set_ylabel('fringe visibility'); ax[2].set_title('Visibility by rule'); ax[2].legend()
fig.tight_layout(); fig.savefig(os.path.join(P, 'item8_gravimeter.png')); plt.close(fig)
print('plots written:', sorted(os.listdir(P)))
