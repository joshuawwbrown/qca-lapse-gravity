"""plots/e_gap_and_speed.png, e_band_cut.png  (recomputes two band cuts; reads results/e_census.json)"""
import io, contextlib, json, math, os
import numpy as np
import plotstyle as PS
import matplotlib.pyplot as plt
with contextlib.redirect_stdout(io.StringIO()):
    import e_census as E
PS.apply()
H = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(H, 'results', 'e_census.json')))
ths = [0.003125, 0.0125, 0.05]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
kinds = [('T0', d['cone']), ('wilson', d['cone']), ('twisted', d['cone']), ('pal', d['palindromic']), ('pal+wilson', d['palindromic']), ('pal+twisted', d['palindromic'])]
for k, src in kinds:
    axs[0].semilogx(ths, [src[k][str(t)]['gap'] for t in ths], 'o-', label=k)
    lo, hi = [src[k][str(t)]['cmin']/2 - 1 for t in ths], [src[k][str(t)]['cmax']/2 - 1 for t in ths]
    axs[1].fill_between(ths, lo, hi, alpha=0.35, label=k)
axs[0].set_xlabel('coin angle th'); axs[0].set_ylabel('smallest |E| outside the box |k_d| < pi/4'); axs[0].set_title('Doubler gap'); axs[0].legend(ncol=2)
axs[1].set_xscale('log'); axs[1].set_xlabel('coin angle th'); axs[1].set_ylabel('c_eff / 2 - 1 over 63 directions (band = spread)'); axs[1].set_title('Cone speed of the massive walker'); axs[1].legend(ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(H, 'plots', 'e_gap_and_speed.png')); plt.close(fig)
t = np.linspace(0, 1, 401)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
for ax, n, ttl in ((axs[0], (1, 1, 1), 'along (1,1,1): k_d = t pi'), (axs[1], (1, 1, 0), 'along (1,1,0): k_x = k_y = t pi')):
    k = np.outer(t*math.pi, np.array(n, float))
    for kind, rho in (('T0', 0.0), ('pal', 0.0), ('pal+twisted', 0.3)):
        ax.plot(t, E.emin(k, 0.05, kind, rho), label=kind)
    ax.set_xlabel('t'); ax.set_title(ttl)
axs[0].set_ylabel('smallest |eigenphase| per tick, th = 0.05'); axs[0].legend()
fig.tight_layout(); fig.savefig(os.path.join(H, 'plots', 'e_band_cut.png')); plt.close(fig)
print('plots written')
