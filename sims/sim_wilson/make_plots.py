"""Plan W plots from results/w1.json (and the band of w_gadget): plots/wilson_valleys.png, wilson_band.png, wilson_excess.png"""
import json, math, os
import numpy as np
import plotstyle as PS
import matplotlib.pyplot as plt
import w_gadget as WG
import w_prereg as P
PS.apply()
HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, 'results', 'w1.json')))
C = dict(G=PS.SERIES[0], Y=PS.SERIES[1], H=PS.SERIES[2], X=PS.SERIES[3])

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, key, title in ((axs[0], 'A_S-cos-12', 'Massless packets (th = 0), seam S-cos-12'), (axs[1], 'V2_S-cos-12', 'Massive packets (th = 0.0125), seam S-cos-12')):
    t = S['tables'][key]
    q = [r['q'] for r in t]
    ax.loglog(q, [r['G'] for r in t], '-o', color=C['G'], ms=6, label='same valley, gadget on')
    ax.loglog(q, [r['Y'] for r in t], '-o', color=C['Y'], ms=6, label='Y valley, gadget on')
    ax.loglog(q, [r['H0'] for r in t], '--s', color=C['H'], ms=6, label='H valleys, gadget off (on: no open channel, 0)')
    ax.loglog(q, [r['X0'] for r in t], '--s', color=C['X'], ms=6, label='X/M valleys, gadget off (on: no open channel, 0)')
    ax.axhline(2.3e-6, color=PS.INK2, lw=1, ls=':')
    ax.text(q[-1], 2.3e-6*1.4, 'Earth-heating bound 2.3e-6', color=PS.INK2, fontsize=8, ha='left')
    ax.set_title(title)
    ax.set_xlabel('packet wavenumber q (per cell)')
    ax.set_ylim(1e-16, 1e-1)
axs[0].set_ylabel('scattered share per start (cells)')
axs[0].legend(loc='lower right')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'wilson_valleys.png'))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.4))
n = 241
ks = np.linspace(-math.pi, math.pi, n)
th = 0.0125
for rho, col, lab in ((0.0, PS.SERIES[0], 'gadget off'), (P.RHO, PS.SERIES[1], f'gadget on (rho = {P.RHO})')):
    E = [min(abs(math.acos(max(-1, min(1, np.trace(WG.tick(kx, ky, th, -rho)).real/2)))) for ky in ks) for kx in ks]
    ax.plot(ks, E, color=col, label=lab)
ax.axhline(4*th, color=PS.INK2, lw=1, ls=':')
ax.text(-3.1, 4*th + 0.02, 'rest energy 4 th = 0.05', color=PS.INK2, fontsize=8)
ax.set_xlabel('k_x (per cell)')
ax.set_ylabel('lowest |quasi-energy| over k_y (per tick)')
ax.set_title('Band floor along k_x, th = 0.0125: H and X/M lifted, G (and Y) kept')
ax.set_ylim(0, 1.4)
ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'wilson_band.png'))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.4))
for rule, col, mk in (('S-cos-12', PS.SERIES[0], 'o'), ('S-cos-16', PS.SERIES[1], 'x')):
    d = S[f'e_over_th_{rule}']
    ax.loglog([a for a, _ in d], [a*b for a, b in d], mk, color=col, ms=7, label=f'{rule}, u = 0.125')
tt = np.array([3e-4, 0.12])
ax.loglog(tt, 2.36*tt, color=PS.INK2, lw=1, ls=':', label='2.36 th')
ax.set_xlabel('coin angle th (mass 2 th per cell)')
ax.set_ylabel('sigma_G(gadget on) / sigma_G(off) - 1')
ax.set_title('Side effect: extra same-valley scattering, linear in the mass')
ax.legend(loc='upper left')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'wilson_excess.png'))
plt.close(fig)
print('plots written')
