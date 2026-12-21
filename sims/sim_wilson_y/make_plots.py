"""Plan WY plots: plots/wy_band.png (free band along a path), plots/wy_valleys.png (probability per valley box after one seam; results/wy1.json)."""
import json, math, os
import numpy as np
import plotstyle as PS
import matplotlib.pyplot as plt
import y_gadget as YG, y_prereg as P
PS.apply()
HERE = P.HERE
TICKS = (('no gadget', 0.0, 0.0, PS.SERIES[0]), ('x gadget (sim_wilson)', P.RHO, 0.0, PS.SERIES[1]), ('x and y gadgets', P.RHO, P.RHO, PS.SERIES[2]))

# ---- band along G - X - M - Y - G - H
pi = math.pi
path = [('G', (0, 0)), ('X', (pi, 0)), ('M', (pi, pi)), ('Y', (0, pi)), ('G', (0, 0)), ('H', (pi/2, pi/2))]
fig, ax = plt.subplots(figsize=(8.4, 4.4))
th, npt = 0.05, 120
for lab, rx, ry, col in TICKS:
    xs, es = [], []
    for i in range(len(path) - 1):
        a, b = np.array(path[i][1]), np.array(path[i + 1][1])
        for t in np.linspace(0, 1, npt, endpoint=(i == len(path) - 2)):
            k = a + t*(b - a)
            xs.append(i + t); es.append(YG.energy(k[0], k[1], th, -rx, -ry, 'B'))
    ax.plot(xs, es, color=col, label=lab, lw=2.0 if ry else 1.6)
ax.axhline(4*th, color=PS.INK2, lw=1, ls=':')
ax.text(4.5, 4*th + 0.06, 'rest energy 4 th', color=PS.INK2, fontsize=8, va='bottom', ha='center')
ax.set_xticks(range(len(path))); ax.set_xticklabels([p[0] for p in path])
ax.set_xlim(0, 5); ax.set_ylim(0, 3.2); ax.set_xlabel('path in the Brillouin zone (H = (pi/2, pi/2))')
ax.set_ylabel('|quasi-energy| per tick')
ax.set_title(f'Free band at th = {th}: the y gadget lifts the Y copy; G is untouched')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3)
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'plots', 'wy_band.png')); plt.close(fig)

# ---- valley boxes after one seam
S = json.load(open(os.path.join(HERE, 'results', 'wy1.json')))
boxes = ['Y', 'X', 'M', 'H', 'other']
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for ax, rule in zip(axs, P.RULES):
    for j, (key, (lab, rx, ry, col)) in enumerate(zip(('0', 'x', 'xy'), TICKS)):
        v = [max(S['runs'][rule][key]['box'][b], 1e-25) for b in boxes]
        ax.plot(np.arange(len(boxes)) + (j - 1)*0.16, v, 'o', color=col, ms=8, label=lab)
    f = [max(S['noseam']['xy']['box'][b], 1e-25) for b in boxes]
    ax.plot(np.arange(len(boxes)), f, '_', color=PS.INK, ms=22, mew=1.5, label='x and y gadgets, mesh without a start (packet floor)')
    ax.set_yscale('log'); ax.set_ylim(1e-25, 1e-5)
    ax.set_xticks(range(len(boxes))); ax.set_xticklabels(['Y', 'X', 'M', 'H', 'other'])
    ax.set_xlim(-0.6, len(boxes) - 0.4)
    ax.set_title(f'Seam {rule}: probability per valley after one start')
    ax.set_xlabel('Brillouin-zone box, width pi/2 (H: 4 boxes, other: 8); below 1e-25 drawn at 1e-25')
axs[0].set_ylabel('probability (packet = 1), rows tapered')
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.legend(h, l, loc='lower center', ncol=4)
fig.savefig(os.path.join(HERE, 'plots', 'wy_valleys.png')); plt.close(fig)
print('plots written')
