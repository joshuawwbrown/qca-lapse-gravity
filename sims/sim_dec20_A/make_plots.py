"""Plots for test A from results/*.json."""
import json
import math
import os

import numpy as np

import plotstyle as PS
from a_common import RES

plt = PS.plt
PS.apply()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
os.makedirs(OUT, exist_ok=True)
J = {n: json.load(open(os.path.join(RES, n + '.json'))) for n in ('a1_round', 'a2_carry', 'a3_budget')}

# 1 bits against tick length
B = J['a3_budget']
fig, ax = plt.subplots(figsize=(7.6, 4.6))
s = np.logspace(0, math.log10(B['tick_max_over_tP']), 50)
short = {'round_clock_atom': 'rounded: mm clock redshift (atom-level angle)', 'round_clock_electron': 'rounded: mm clock redshift (electron angle)',
         'round_cliff': 'rounded: no cliff across a 1 cm body', 'round_electron_nonzero': 'rounded: electron angle is not zero',
         'carry_coherence': 'carry: 70 s matter-wave hold', 'carry_heat': 'carry: Earth heat 47 TW'}
for i, r in enumerate(B['rows']):
    ax.plot(s, r['b_planck'] - r['slope']*np.log2(s), color=PS.SERIES[i], ls='--' if r['key'].startswith('carry') else '-', label=short[r['key']])
ax.axhline(B['U_bits_clock'], color=PS.INK2, lw=1, ls=':')
ax.text(3e5, B['U_bits_clock'] + 1.5, 'U register: 66.8 bits (clocks), any tick', color=PS.INK2, fontsize=8)
ax.set_xscale('log')
ax.set_xlabel('tick length / Planck time  (right edge: cell = 8e-28 m, the largest allowed)')
ax.set_ylabel('bits of a radian needed in the coin angle')
ax.set_title('Test A: bit budget against tick length (each line: fewer bits would already have been seen)')
ax.set_ylim(40, 165)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2)
fig.set_size_inches(7.6, 5.6)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'a_bits_vs_tick.png')); plt.close(fig)

# 2 rounded rule: fall error against bits
A1 = J['a1_round']
fig, ax = plt.subplots(figsize=(7.6, 4.6))
F = A1['falls']['seam 8x farther']
bits = sorted(int(b) for b in next(iter(F.values()))['dev'])
for i, (m, v) in enumerate(F.items()):
    ax.plot(bits, [abs(v['dev'][str(b)]) for b in bits], 'o-', ms=3, lw=1.2, color=PS.SERIES[i], label=f'lattice mass {m}')
ax.plot(bits, [15*2.0**-b for b in bits], color=PS.INK2, lw=1, ls=':', label='15 x 2^-b (guide)')
ax.axvspan(7.5, 12.5, color=PS.GRID, zorder=0)
ax.text(7.7, 3e-9, 'tread taller than\nthe packet: erratic', fontsize=8, color=PS.INK2)
ax.set_yscale('log'); ax.set_xlabel('bits b (coin angle rounded to 2^-b rad, no carry)'); ax.set_ylabel('|fall / exact fall - 1|')
ax.set_title('Rounded rule: free-fall error against bits (ring 32768, g = 2e-5, 2000 ticks)')
ax.legend(ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'a_round_fall.png')); plt.close(fig)

# 3 carry rule
C = J['a2_carry']
fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9))
T = [r['T'] for r in C['loss_vs_T']]
axs[0].loglog(T, [r['lost'] for r in C['loss_vs_T']], 'o-', label='measured 1 - F (b = 12)')
axs[0].loglog(T, [0.16*4.0**-12*t for t in T], color=PS.INK2, ls=':', lw=1, label='0.16 eps^2 T (registered)')
axs[0].xaxis.set_minor_formatter(PS.matplotlib.ticker.NullFormatter()); axs[0].set_xlabel('ticks'); axs[0].set_ylabel('overlap lost against the exact rule'); axs[0].set_title('Carry rule: loss grows with time'); axs[0].legend()
ph = {float(k): v for k, v in C['uniform_scan'].items()}
ph.update({float(k): v['coef_random'] for k, v in C['uniform'].items()})
xs = sorted(ph)
axs[1].semilogy(xs, [ph[x] for x in xs], 'o-', label='measured, uniform angle')
axs[1].semilogy(xs, [x*(1 - x) for x in xs], color=PS.INK2, ls=':', lw=1, label='phi (1 - phi): my expectation (it is only the floor)')
axs[1].set_xlabel('fractional part phi of angle / quantum'); axs[1].set_ylabel('(1 - F) / (eps^2 T)'); axs[1].set_title('Loss coefficient against the fraction'); axs[1].legend()
q = np.array(C['spectrum_T8000']['q']); d = np.array(C['spectrum_T8000']['carry']) - np.array(C['spectrum_T8000']['exact'])
nb = 64
qq = q.reshape(nb, -1).mean(1); dd = d.reshape(nb, -1).sum(1)
axs[2].bar(qq, np.clip(dd, 0, None), width=qq[1] - qq[0], color=PS.SERIES[0])
axs[2].axvline(math.pi/4, color=PS.INK2, lw=1, ls=':'); axs[2].axvline(-math.pi/4, color=PS.INK2, lw=1, ls=':')
axs[2].set_xlabel('wavenumber k (rad per cell)'); axs[2].set_ylabel('probability gained per bin'); axs[2].set_title('Where the lost overlap goes (T = 8000)')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'a_carry_loss.png')); plt.close(fig)

# 4 staircase
S = A1['stair']
fig, ax = plt.subplots(figsize=(7.6, 4.2))
h = np.array(S['heights'])/S['step']
ax.plot(h, np.array(S['narrow']['measured'])/S['eps'], 'o-', ms=3, label='narrow packet (0.07 tread): measured')
ax.plot(h, np.array(S['narrow']['average'])/S['eps'], color=PS.INK2, lw=1, ls=':', label='packet average of the rounding error')
ax.plot(h, np.array(S['wide']['measured'])/S['eps'], 's-', ms=3, color=PS.SERIES[1], label='wide packet (2 treads): measured')
ax.set_xlabel('height (treads)'); ax.set_ylabel('clock-rate error / quantum'); ax.set_title('Rounded rule: clock rate against height is a sawtooth around the true redshift')
ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'a_stair.png')); plt.close(fig)
print('plots written:', sorted(os.listdir(OUT)))
