"""plots/c_shift_vs_theta.png, c_fall_directions.png, c_pair.png, d_move.png  (reads results/*.json)"""
import json, os
import numpy as np
import plotstyle as PS
import matplotlib.pyplot as plt
PS.apply()
H = os.path.dirname(os.path.abspath(__file__))
ld = lambda n: json.load(open(os.path.join(H, 'results', n + '.json')))
b = ld('c1_band')
th = np.array([r['th'] for r in b['fall']])
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.loglog(th, [r['Fb'] - 1 for r in b['fall']], 'o-', label='both gadgets: F - 1')
ax.loglog(th, [abs(r['F0'] - 1) for r in b['fall']], 's-', label='no gadgets: |F - 1|')
ax.loglog(th, 0.5646*th, color=PS.INK2, lw=1, ls='--', label='0.565 th')
ax.set_xlabel('coin angle th (rest energy 4 th per tick)'); ax.set_ylabel('free-fall factor a / (g c^2) - 1')
ax.set_title('Free-fall shift grows linearly with the coin angle'); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(H, 'plots', 'c_shift_vs_theta.png')); plt.close(fig)

w = ld('c1_walk')['fall']
fig, ax = plt.subplots(figsize=(6, 3.8))
dirs = ['10', '01', '11', '21']
for i, (t, rho) in enumerate([(0.1, 'none'), (0.1, 'both'), (0.05, 'none'), (0.05, 'both')]):
    ax.plot(range(4), [w[f'{t}_{d}_{rho}']['F_wave'] for d in dirs], 'o-', label=f'th {t}, {rho}: wave')
    ax.plot(range(4), [w[f'{t}_{d}_{rho}']['F_ray'] for d in dirs], 'x', color=PS.INK, ms=7)
ax.set_xticks(range(4)); ax.set_xticklabels(['(1,0)', '(0,1)', '(1,1)', '(2,1)'])
ax.set_xlabel('direction of the field'); ax.set_ylabel('a / (g c^2), packet at rest')
ax.set_title('Packet free fall on the 2D torus (crosses: band rays)'); ax.legend(ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(H, 'plots', 'c_fall_directions.png')); plt.close(fig)

p = ld('c1_pair')['rows']
fig, ax = plt.subplots(figsize=(6, 3.8))
for t in (0.05, 0.025):
    rr = [r for r in p if r['th'] == t]
    ax.plot([r['beta'] for r in rr], [r['R'] - 1 for r in rr], 'o-', label=f'th {t}')
ax.axhline(0, color=PS.AXIS, lw=1)
ax.set_xlabel('binding fraction beta'); ax.set_ylabel('R - 1  (pair fall / free fall - 1)')
ax.set_title('Bound pair with the gadget: deficit of order the binding fraction'); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(H, 'plots', 'c_pair.png')); plt.close(fig)

d = ld('d_move')
Ts = [1, 4, 16, 64, 256, 1024]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for ax, key, ttl in ((axs[0], 'reg', "registered ramp rule"), (axs[1], 'flip', "post-hoc rule 'flip'")):
    for rho, lab in (('0.3', 'both gadgets'), ('0.0', 'no gadgets')):
        if key == 'reg':
            hi = [d['runs'][f'{rho}_move_{T}']['high'] for T in Ts]; kx = [d['runs'][f'{rho}_move_{T}']['kx'] for T in Ts]
        else:
            hi = [d['flip'][f'{rho}_{T}']['move']['high'] for T in Ts]; kx = [d['flip'][f'{rho}_{T}']['move']['kx'] for T in Ts]
        ax.loglog(Ts, hi, 'o-', label=f'{lab}: |E| > 0.55')
        ax.loglog(Ts, kx, 's--', label=f'{lab}: |k_x| >= pi/4')
    ax.set_xlabel('ramp length T (ticks)'); ax.set_title(ttl)
axs[0].set_ylabel('share per density (x cells)'); axs[1].legend()
fig.suptitle('Moving one column start under the rest state: no ramp tried is adiabatic', x=0.01, ha='left', fontweight='bold')
fig.tight_layout(); fig.savefig(os.path.join(H, 'plots', 'd_move.png')); plt.close(fig)
print('plots written')
