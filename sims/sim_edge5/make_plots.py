"""sim_edge5 plots from results/summary.json: burn_phase_scaling.png, burn_phase_cause.png."""
import json
import os

import numpy as np

import plotstyle
from plotstyle import plt, SERIES, INK, INK2
from matplotlib.ticker import NullFormatter

plotstyle.apply()
HERE = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(HERE, 'results', 'summary.json')))
sc = J['scale']['rows']
lab = {'dm_theta': 'walk, gravity through theta(x) (density matrix)', 'walk': 'walk, gravity as a potential (exact slice)',
       'lattice1': 'one band, lattice dispersion', 'dirac1': 'one band, sqrt(m^2 + k^2)'}
mk = {'dm_theta': 'o', 'walk': 's', 'lattice1': '^', 'dirac1': 'D'}

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
for j, (col, ttl, form) in enumerate(((1, 'Burn-induced shift of the gravity phase', J['scale']['formula_grav']), (2, 'Burn-induced shift at g = 0', J['scale']['formula_shift0']))):
    a = ax[j]
    for i, b in enumerate(('dm_theta', 'walk', 'lattice1', 'dirac1')):
        s = np.array([r[0] for r in sc[b]])
        y = np.abs(np.array([r[col] for r in sc[b]]))
        a.plot(s, y, marker=mk[b], color=SERIES[i], label=lab[b], lw=1.6 if b != 'dm_theta' else 0, ms=7 if b == 'dm_theta' else 4, zorder=5 if b == 'dm_theta' else 3)
    ss = np.array([0.5, 8.0])
    a.plot(ss, abs(form)/ss**2, color=INK2, ls='--', lw=1.2, label='first-order formula x 1/s^2 (one band)')
    a.set_xscale('log')
    a.set_yscale('log')
    a.set_xticks([0.5, 1, 2, 4, 8])
    a.set_xticklabels(['0.5', '1', '2', '4', '8'])
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel('refinement s  (cell/s, tick/s^2;  v/c, kick/mc and gT/c all ~ 1/s)')
    a.set_ylabel('|phase shift|  [rad]')
    a.set_title(ttl)
    a.axhline(2e-3, color=INK2, lw=0.8, ls=':')
    a.text(0.52, 2.2e-3, 'sim_edge4 tolerance 2e-3', color=INK2, fontsize=7.5)
ax[0].legend(loc='lower left')
ax[0].annotate('registered geometry', xy=(1.0, abs(J['registered']['n2048']['grav_shift'])), xytext=(1.25, 2.6e-2), color=INK, fontsize=8, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
fig.suptitle('Same Schroedinger-level experiment on finer lattices: the shift falls as 1/s^2 = 1/c^2 (relativistic kinematics, not a lattice artefact)', x=0.01, ha='left', fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(HERE, 'plots', 'burn_phase_scaling.png'))
plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.6))
a = ax[0]
c = J['cause']
rows = [('Galilean\n(quadratic H)', c['parab1']['grav_shift']), ('one band\nDirac', c['dirac1']['grav_shift']), ('one band\nlattice', c['lattice1']['grav_shift']),
        ('walk,\npotential', c['walk']['grav_shift']), ('walk,\ntheta(x),\n2048 cells', J['registered']['n2048']['grav_shift']), ('same, 1024\ncells (as\nregistered)', J['registered']['n1024']['grav_shift'])]
x = np.arange(len(rows))
bars = a.bar(x, [abs(v)*1e3 for _, v in rows], color=[SERIES[0]]*5 + [SERIES[1]], width=0.62)
for xi, (_, v) in zip(x, rows):
    a.text(xi, abs(v)*1e3 + 0.3, f"{v*1e3:+.1f}" if abs(v) > 1e-6 else f"{v:.0e}", ha='center', fontsize=8)
a.set_xticks(x)
a.set_xticklabels([n for n, _ in rows], fontsize=7.5)
a.set_ylabel('|shift of the gravity phase|  [mrad]')
a.set_title('Which ingredient moves the phase')
a.grid(axis='x', visible=False)
a = ax[1]
ps = J['scans']['power']
a.plot([p for p, _, _ in ps], [abs(b) for _, b, _ in ps], marker='o', color=SERIES[0], label='gravity phase')
a.plot([p for p, _, _ in ps], [abs(c_) for _, _, c_ in ps], marker='s', color=SERIES[1], label='g = 0')
pp = np.array([0.25, 1.0])
a.plot(pp, abs(ps[0][1])*pp/0.25, color=INK2, ls='--', lw=1.0, label='linear in the burn rate')
a.set_xscale('log')
a.set_yscale('log')
a.set_xticks([0.25, 0.5, 1.0])
a.set_xticklabels(['0.25', '0.5', '1'])
a.xaxis.set_minor_formatter(NullFormatter())
a.yaxis.set_minor_formatter(NullFormatter())
a.set_xlabel('burn strength p  (factor F^p per tick)')
a.set_ylabel('|phase shift|  [rad]')
a.set_title('Burn rate (density matrix, theta(x))')
a.legend()
a = ax[2]
ks = J['scans']['kappa']
a.plot([k[1] for k in ks], [abs(k[2]) for k in ks], marker='o', color=SERIES[0], label='gravity phase')
a.plot([k[1] for k in ks], [abs(k[3]) for k in ks], marker='s', color=SERIES[1], label='g = 0')
a.set_xscale('log')
a.set_yscale('log')
a.set_xticks([0.05, 0.1, 0.2, 0.4])
a.set_xticklabels(['0.05', '0.1', '0.2', '0.4'])
a.xaxis.set_minor_formatter(NullFormatter())
a.yaxis.set_minor_formatter(NullFormatter())
a.set_xlabel('kick velocity v/c at fixed lattice, g and T')
a.set_ylabel('|phase shift|  [rad]')
a.set_title('Kick size alone does not remove it')
a.text(0.056, abs(ks[-1][2])*0.95, 'arms open only 6.5 R0', fontsize=7.5, color=INK2)
a.legend(loc='lower left')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'burn_phase_cause.png'))
plt.close(fig)
print('plots written')
