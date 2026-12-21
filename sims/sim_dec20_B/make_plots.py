"""Plots for test B from results/*.json and results/b2_split_maps.npz."""
import json
import math
import os

import numpy as np

import plotstyle as PS
from b_common import RES

plt = PS.plt
PS.apply()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
os.makedirs(OUT, exist_ok=True)
J = {n: json.load(open(os.path.join(RES, n + '.json'))) for n in ('b1_theater', 'b2_split', 'b4_window')}
b1, b2, b4 = J['b1_theater'], J['b2_split'], J['b4_window']

# 1 signalling against field strength
U0s = sorted({float(k.split('|')[1]) for k in b1['tv']})
get = lambda rule, kind, ang='0.0000': [b1['tv'][f'{rule}|{u:g}'][ang][kind] if f'{rule}|{u:g}' in b1['tv'] else np.nan for u in U0s]
fig, ax = plt.subplots(figsize=(7.6, 4.8))
series = [('R5a: settled place, jump on posting (probe only)', 'R5a', 'probe', '-'), ('R4: hidden place, one weak probe (probe + port)', 'R4', 'joint', '-'),
          ('R1a: conditioned mean (probe + port)', 'R1a', 'joint', '--'), ('R1a: conditioned mean (probe only)', 'R1a', 'probe', '-'),
          ('R6a if the merged mean followed postings (probe only)', 'R6a_cond', 'probe', '-'), ('R2: per branch', 'R2', 'joint', '-'), ('R3: per branch + resolution', 'R3', 'joint', '-'),
          ('R1b: unconditioned mean', 'R1b', 'joint', '-'), ('R6a: merge below eps', 'R6a', 'joint', '-')]
for i, (lab, rule, kind, ls) in enumerate(series):
    ax.loglog(U0s, get(rule, kind), 'o' + ls, ms=4, color=PS.SERIES[i % len(PS.SERIES)], label=lab)
ax.plot([U0s[-1]], [b1['tv']['R0|0.01']['0.0000']['joint']], 's', color=PS.INK, label='R0: burn record (rule 22)')
ax.axhline(1e-12, color=PS.INK2, lw=1, ls=':')
ax.text(U0s[0], 2e-12, 'registered floor 1e-12', fontsize=8, color=PS.INK2)
ax.xaxis.set_minor_formatter(PS.matplotlib.ticker.NullFormatter()); ax.set_xticks(U0s); ax.set_xticklabels([f'{u:g}' for u in U0s])
ax.set_xlabel('field strength U0'); ax.set_ylabel("shift of Bob's statistics (total variation)")
ax.set_title("Which rules let Alice's choice of measurement shift Bob's statistics")
ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'b_signal.png'), bbox_inches='tight'); plt.close(fig)

# 2 split maps
M = np.load(os.path.join(RES, 'b2_split_maps.npz'))
axv = M['axis']
fig, axs = plt.subplots(2, 3, figsize=(10.5, 7.0))
names = (('180', '180-degree split (0.5 / 0.5)'), ('90', '90-degree split (0.5 / 0.5)'), ('3way', 'three-way split (0.3 / 0.4 / 0.3)'))
for c_, (nm, title) in enumerate(names):
    for r_, (rule, rl) in enumerate((('r2', 'per branch (R2)'), ('mf', 'mean field (R1)'))):
        a = axs[r_, c_]
        a.imshow(M[f'{nm}_big_{rule}'].T, origin='lower', extent=(axv[0], axv[-1], axv[0], axv[-1]), cmap='Blues')
        a.plot([0], [0], '+', color=PS.INK, ms=8)
        a.set_xlim(-10, 10); a.set_ylim(-10, 10); a.grid(False)
        a.set_title(title if r_ == 0 else '', fontsize=9)
        a.set_xlabel('test-mass momentum x / spread'); a.set_ylabel(rl if c_ == 0 else '', fontsize=8)
fig.suptitle('Test-mass momentum after the split experiments, single-branch kick K = 6 spreads (+ marks zero kick).\nTop row is also what R3, R4 and R0 give over many runs, one spot per run.', x=0.02, ha='left', fontweight='bold', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'b_split_maps.png')); plt.close(fig)

# 3 1D two-body
q = np.array(b2['two_body_q']); r = b2['two_body'][-1]
fig, ax = plt.subplots(figsize=(7.6, 4.4))
sel = np.abs(q) < 0.35
ax.plot(q[sel], np.array(r['dist'])[sel], label='per branch (R2): source in both places')
ax.plot(q[sel], np.array(r['dist_L'])[sel], ls='--', label='source at the left place only (one run of R3 / R4 / R0)')
ax.plot(q[sel], np.array(r['dist_mean'])[sel], label='mean field (R1)')
ax.set_xlabel('test-mass momentum (rad per cell)'); ax.set_ylabel('probability per momentum bin')
ax.set_title(f"1D walk, source split to +-60 cells around the test mass, U0 = {r['U0']}")
ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'b_twobody.png')); plt.close(fig)

# 4 Diosi-Penrose window
W = b4['window']
R0 = [w['R0'] for w in W]
fig, ax = plt.subplots(figsize=(7.6, 4.8))
ax.loglog(R0, [w['k_radiation'] for w in W], label='Gran Sasso radiation bound (kappa must be above; scaling in kappa is mine)')
ax.loglog(R0, [w['k_heat'] for w in W], label='Earth heat 47 TW (kappa must be above)')
ax.loglog(R0, [w['k_cluster'] for w in W], label='record sodium cluster keeps its fringes (kappa must be above)')
ax.loglog(R0, [w['k_gie'] for w in W], color=PS.INK, ls='--', label='QGEM entanglement survives only above this line')
ax.fill_between(R0, 1e-30, [w['k_min'] for w in W], color=PS.GRID, zorder=0)
ax.axhline(1.0, color=PS.INK2, lw=1, ls=':'); ax.text(2e-9, 3e-3, 'dotted: kappa = 1, parameter-free Diosi-Penrose', fontsize=8, color=PS.INK2)
ax.set_ylim(1e-28, 1e16); ax.set_xlabel('smearing length R0 (m)'); ax.set_ylabel('kappa (resolution rate = E_G / hbar kappa)')
ax.set_title('Rule R3: allowed window (grey = excluded) and where it kills gravity-mediated entanglement')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=1)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'b_window.png'), bbox_inches='tight'); plt.close(fig)

# 5 entanglement by rule
g = b1['gie']
fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.8))
rules = list(g['negativity'])
axs[0].bar(range(len(rules)), [abs(g['negativity'][r_]) for r_ in rules], color=PS.SERIES[0])
axs[0].set_xticks(range(len(rules))); axs[0].set_xticklabels(rules); axs[0].set_ylabel('negativity (source, second mass)'); axs[0].set_title('Entanglement of two masses, by rule')
e = sorted((float(k), v) for k, v in g['r6a_scan'].items())
axs[1].semilogx([a for a, _ in e], [max(b, 0) for _, b in e], 'o-'); axs[1].set_xlabel('merge precision eps / U0'); axs[1].set_ylabel('negativity / R2'); axs[1].set_title('R6a: merging switches it off')
l = sorted((float(k), v) for k, v in b1['gie_posthoc']['r3_scan'].items())
axs[2].semilogy([a for a, _ in l], [b for _, b in l], 'o-', label='R3 kernel'); axs[2].semilogy([a for a, _ in l], [math.exp(-a) for a, _ in l], color=PS.INK2, ls=':', lw=1, label='exp(-lambda T)')
axs[2].set_xlabel('lambda T'); axs[2].set_ylabel('negativity / R2'); axs[2].set_title('R3: resolution removes it'); axs[2].legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'b_gie.png')); plt.close(fig)
print('plots written:', sorted(os.listdir(OUT)))
