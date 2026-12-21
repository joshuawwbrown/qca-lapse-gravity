"""Plan G plots: plots/massive_valleys_vs_speed.png, massive_floor_scaling.png, massive_H_valley.png"""
import glob, json, math, os
import numpy as np
import plotstyle as PS
import matplotlib.pyplot as plt
import g_prereg as P

HERE = os.path.dirname(os.path.abspath(__file__))
PS.apply()
R = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, 'results', 'runs', '*.json'))]
PH = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, 'results', 'posthoc', '*.json'))]
T_of = lambda u: (math.sqrt(1 + u*u) - 1)/u
sel = lambda run, rule: sorted([r for r in R if r['job']['run'] == run and r['rule'] == rule], key=lambda r: (-r['job']['u'], -r['th']))
C = PS.SERIES

# 1. valleys against speed
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, run, th in ((axs[0], 'V1', 0.1), (axs[1], 'V2', 0.0125)):
    for rule, ls, lw in (('S-cos-12', '-', 2.0), ('S-cos-16', '--', 1.3)):
        rows = sel(run, rule)
        v = [r['v'] for r in rows]
        for key, lab, col in (('sigma_G', 'same valley (q/4)', C[0]), ('sigma_X', 'X/M valleys', C[1]), ('sigma_H', 'H valleys (massless)', C[2]), ('sigma_Y', 'Y valley', C[3])):
            ax.loglog(v, [r[key] for r in rows], ls, color=col, lw=lw, marker='o' if ls == '-' else None, ms=3.5, label=lab if ls == '-' else None)
    ax.axhline(P.BOUND, color=PS.INK, lw=1, ls=':')
    ax.text(ax.get_xlim()[0]*1.3 if False else 1.5e-4 if run == 'V1' else 1.2e-3, P.BOUND*1.5, 'Earth-heating bound 2.3e-6', fontsize=8, color=PS.INK)
    ax.axhline(P.FX['S-cos-12'], color=C[1], lw=0.8, ls=':')
    ax.text(0.25, P.FX['S-cos-12']*1.5, 'massless floor (12)', fontsize=7, color=C[1], ha='right')
    ax.set_title(f'coin angle {th} (rest energy {4*th:g} per tick)')
    ax.set_xlabel('speed v/c')
axs[0].set_ylabel('loss, cells per mesh start')
axs[0].set_ylim(1e-15, 1e-1)
axs[0].legend(loc='lower right')
fig.suptitle('Massive packets at one mesh seam: loss by valley against speed (solid: 12-column splice, dashed: 16-column)', x=0.01, ha='left', fontsize=10, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'massive_valleys_vs_speed.png'))
plt.close(fig)

# 2. floor scaling
fig, ax = plt.subplots(figsize=(7.2, 4.6))
allr = [r for r in R + PH if r['job']['run'] in ('V1', 'V2', 'T1', 'T2', 'PH')]
ths = sorted({round(r['th'], 10) for r in allr if r['th'] <= 0.0126}, reverse=True)
cm = plt.get_cmap('viridis')
for rule, mk in (('S-cos-12', 'o'), ('S-cos-16', 's')):
    rows = [r for r in allr if r['rule'] == rule and abs(r['th'] - 0.1) < 1e-9]
    ax.loglog([r['job']['u']/r['th'] for r in rows], [r['sigma_X']/P.FX[rule] for r in rows], mk, color=PS.AXIS, ms=4, label=f'{rule[2:]}, coin angle 0.1 (coarse)')
    rows = [r for r in allr if r['rule'] == rule and r['th'] <= 0.0126]
    sc = ax.scatter([r['job']['u']/r['th'] for r in rows], [r['sigma_X']/P.FX[rule] for r in rows], c=[math.log10(r['th']) for r in rows], cmap=cm, marker=mk, s=22, zorder=3,
                    label=f'{rule[2:]}, coin angle <= 0.0125')
x = np.logspace(-2.5, 3.2, 50)
ax.loglog(x[x < 0.6], 0.3*x[x < 0.6]**2, color=PS.INK2, lw=1, ls='--')
ax.text(0.012, 2.5e-4, 'slope 2', fontsize=8, color=PS.INK2)
ax.axhline(1, color=PS.INK, lw=1, ls=':')
ax.text(0.004, 1.3, 'massless floor', fontsize=8)
ax.annotate('orbital-speed nucleon,\nPlanck cells: x = 2.6e15', xy=(1500, 1), xytext=(30, 0.02), fontsize=8, arrowprops=dict(arrowstyle='->', color=PS.INK2))
fig.colorbar(sc, ax=ax, label='log10 coin angle')
ax.set_xlabel('x = (momentum / mass) / coin angle')
ax.set_ylabel('X/M-valley loss / massless floor')
ax.set_title('The X/M floor is at full strength for matter once v/c >> coin angle')
ax.legend(loc='lower right')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'massive_floor_scaling.png'))
plt.close(fig)

# 3. H valleys
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, rule in zip(axs, P.RULES):
    rows = [r for r in allr if r['rule'] == rule]
    us = sorted({round(r['job']['u'], 10) for r in rows if r['job']['run'] in ('T1', 'T2', 'PH')}, reverse=True)
    for i, u in enumerate(us):
        rr = sorted([r for r in rows if abs(r['job']['u'] - u) < 1e-12], key=lambda r: r['th'])
        ax.loglog([r['th'] for r in rr], [r['sigma_H']/T_of(u) for r in rr], '-o', color=C[i % len(C)], ms=3.5, lw=1.5, label=f'u = {u:.3g}')
    th = np.logspace(-4.1, -0.7, 30)
    ax.loglog(th, P.CH[rule]*np.sqrt(2*th), color=PS.INK, lw=1, ls=':', label='c_H sqrt(2 th) (massless law)')
    ax.set_title(f'{rule[2:]} splice')
    ax.set_xlabel('coin angle (mass, cell units)')
axs[0].set_ylabel('H-valley loss / T,  T = tanh(rapidity/2) ~ v/2c')
axs[0].legend(loc='upper left', ncol=2)
fig.suptitle('Leak of massive packets into the massless H valleys (u = momentum / mass)', x=0.01, ha='left', fontsize=10, fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'plots', 'massive_H_valley.png'))
plt.close(fig)
print('plots written:', sorted(os.listdir(os.path.join(HERE, 'plots'))))
