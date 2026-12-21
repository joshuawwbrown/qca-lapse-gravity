"""Plots for the C2 design study, from results/*.json only."""
import json
import os

import numpy as np

import plotstyle as PS
import thresholds as TH
from plotstyle import plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES, PLOTS = os.path.join(HERE, 'results'), os.path.join(HERE, 'plots')
PS.apply()
COL = {'A': PS.SERIES[0], 'B': PS.SERIES[1], 'C': PS.SERIES[2], 'D': PS.SERIES[3]}
NAME = {'A': 'A staggered coin (f^2 hop)', 'B': 'B fractional gate (adopted)', 'C': 'C staggered coin (f hop)', 'D': 'D phase gradient'}
MARK = {'A': 'o', 'B': 's', 'C': '^', 'D': 'D'}
load = lambda n: json.load(open(os.path.join(RES, n)))


def speed_tick():
    d = load('t1.json')['uniform']
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ff = np.linspace(0.5, 1, 100)
    ax[0].plot(ff, ff**2, color=PS.INK, lw=1, ls='--', label='target f^2')
    ax[1].plot(ff, ff, color=PS.INK, lw=1, ls='--', label='target f')
    for r in 'ABC':
        f = [q['f'] for q in d[r]['rows']]
        ax[0].plot(f, [q['v'] for q in d[r]['rows']], marker=MARK[r], color=COL[r], lw=1.2, label=NAME[r])
        ax[1].plot(f, [q['tick']/TH.VG['m'] for q in d[r]['rows']], marker=MARK[r], color=COL[r], lw=1.2, label=NAME[r])
    ax[0].set_title('Light: packet speed in uniform f (k0 = 0.15)')
    ax[0].set_xlabel('clock rate f')
    ax[0].set_ylabel('cells per step')
    ax[1].set_title('Matter at rest: tick rate / m')
    ax[1].set_xlabel('clock rate f')
    ax[1].set_ylabel('phase per step / m')
    ax[0].legend()
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'c2_speed_and_tick.png'))
    plt.close(fig)


def light():
    d = load('t2.json')
    t1 = load('t1.json')
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    rules = 'ABCD'
    for j, (key, tgt, tol, ttl) in enumerate((('bend', TH.BEND_TARGET, TH.BEND_TOL, 'Light bending x b / (GM/c^2), rays, b/a = 1e4'), ('shapiro', TH.SHAPIRO_TARGET, TH.SHAPIRO_TOL, 'Shapiro delay factor, rays, b/a = 1e4'))):
        vals = [d['rays'][r]['rows'][-1][key] for r in rules]
        ax[j].axhspan(tgt*(1 - tol), tgt*(1 + tol), color=PS.GRID, zorder=0)
        ax[j].axhline(tgt, color=PS.INK, lw=1, ls='--')
        ax[j].bar(range(4), vals, width=0.55, color=[COL[r] for r in rules])
        for i, v in enumerate(vals):
            ax[j].text(i, max(v, 0) + 0.04*tgt, f'{v:.3f}', ha='center', color=PS.INK, fontsize=9)
        ax[j].set_xticks(range(4))
        ax[j].set_xticklabels(['A', 'B', 'C', 'D (k = k_ref)'])
        ax[j].set_ylim(0, tgt*1.18)
        ax[j].set_title(ttl)
        ax[j].text(1.0, tgt*0.985, f'target {tgt:g} (band: 1%)', va='top', ha='center', color=PS.INK2, fontsize=8)
    ks = [v[0] for v in d['by_k']['A']] + [TH.RAY['k']]
    bA = [v[1] for v in d['by_k']['A']] + [d['rays']['A']['rows'][0]['bend']]
    bD = [v[1] for v in d['by_k']['D']] + [d['rays']['D']['rows'][0]['bend']]
    o = np.argsort(ks)
    ax[2].axhline(4.0, color=PS.INK, lw=1, ls='--')
    ax[2].plot(np.array(ks)[o], np.array(bA)[o], marker='o', color=COL['A'], label='A')
    ax[2].plot(np.array(ks)[o], np.array(bD)[o], marker='D', color=COL['D'], label='D (tuned at k = 0.05)')
    ax[2].set_xscale('log')
    ax[2].set_xlabel('wavenumber k (rad per cell)')
    ax[2].set_title('Bending against wavelength, b/a = 1e3')
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'c2_light_bending_shapiro.png'))
    plt.close(fig)
    # Shapiro 1D against k^2
    fig, ax = plt.subplots(figsize=(5.5, 4))
    pts = [(t1['shapiro1d']['A']['k0'], t1['shapiro1d']['A']['factor'], t1['shapiro1d']['A']['own'])]
    for k in (0.1, 0.05, 0.025):
        e = t1[f'shapiro1d_posthoc_k{k}']['A']
        pts.append((k, e['factor'], e['own']))
    pts.sort()
    k2 = [p[0]**2 for p in pts]
    ax.axhspan(2*0.99, 2*1.01, color=PS.GRID, zorder=0)
    ax.axhline(2.0, color=PS.INK, lw=1, ls='--')
    ax.plot(k2, [p[2] for p in pts], marker='s', color=PS.INK2, lw=1, label='ray of own dispersion (centre)')
    ax.plot(k2, [p[1] for p in pts], marker='o', color=COL['A'], lw=0, label='wave packet (wide packets read low: see t1.txt)')
    ax.set_xlabel('k0^2')
    ax.set_ylabel('delay factor')
    ax.set_title('Rule A, 1D Shapiro factor against k^2\n(k0 = 0.2 registered; others post hoc)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'c2_shapiro_1d_vs_k.png'))
    plt.close(fig)


def gravimeter():
    d = load('t3.json')
    tags = [k for k in d if isinstance(d[k], dict)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    y = np.arange(len(tags))
    cols = [COL['B'] if t.startswith('B') else COL['C'] if t.startswith('C') else COL['A'] for t in tags]
    ax[0].barh(y, [abs(d[t]['rel']) for t in tags], color=cols, height=0.5)
    ax[0].axvline(TH.GRAV_PHASE_TOL, color=PS.INK, lw=1, ls='--')
    ax[0].text(TH.GRAV_PHASE_TOL*0.93, -0.45, 'allowed 1e-3', color=PS.INK2, fontsize=8, ha='right', va='center')
    ax[0].set_xscale('log')
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(tags)
    ax[0].invert_yaxis()
    ax[0].set_title('Gravimeter phase: |sim / own eikonal - 1|')
    ax[1].barh(y - 0.17, [d[t]['V_dev'] for t in tags], color=cols, height=0.3, label='raw |1 - V_on/V_off| (registered)')
    ax[1].barh(y + 0.17, [d[t]['sector']['ens_loss'] if d[t]['sector'] else np.nan for t in tags], color=PS.INK2, height=0.3, label='sublattice ensemble loss (post hoc)')
    ax[1].axvline(TH.VIS_TOL, color=PS.INK, lw=1, ls='--')
    ax[1].text(TH.VIS_TOL*0.8, -0.47, 'allowed 1e-6', color=PS.INK2, fontsize=8, ha='right', va='center')
    ax[1].set_xscale('log')
    ax[1].set_yticks(y)
    ax[1].set_yticklabels([])
    ax[1].invert_yaxis()
    ax[1].set_title('Visibility change with the clock gradient')
    ax[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'c2_gravimeter.png'))
    plt.close(fig)


def edges():
    d = load('t5.json')
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, row in enumerate(d['slab']):
        ax[0].plot([r[0] for r in row['rows']], [r[1] for r in row['rows']], marker='o', color=PS.SERIES[i], label=f"f_slab = {row['f']}")
    ax[0].axhline(d['slab_smooth'], color=PS.INK2, lw=1, ls=':')
    ax[0].text(1, d['slab_smooth']*1.5, 'f = 0.9, 1000 cells, edges blurred over 40 cells', color=PS.INK2, fontsize=8)
    ax[0].legend(loc='center right')
    ax[0].set_xscale('log')
    ax[0].set_yscale('log')
    ax[0].set_xlabel('slab width (cells), sharp edges')
    ax[0].set_ylabel('share of light turned back')
    ax[0].set_title('Rule A: sharp-edged slow slab (exploratory)')
    names = []
    for r in d['noise']:
        if r['rule'] not in names:
            names.append(r['rule'])
    for i, nme in enumerate(names):
        rows = [r for r in d['noise'] if r['rule'] == nme]
        ax[1].plot([r['s'] for r in rows], [max(r['matter_loss'], 1e-12) for r in rows], marker='o', color=PS.SERIES[i], label=nme + ': matter')
        ax[1].plot([r['s'] for r in rows], [max(r['light_loss'], 1e-12) for r in rows], marker='^', ls='--', lw=1, color=PS.SERIES[i], label=nme + ': light')
    ax[1].set_xscale('log')
    ax[1].set_yscale('log')
    ax[1].set_xlabel('rms cell-to-cell noise in f')
    ax[1].set_ylabel('loss over 3000 steps')
    ax[1].set_title('Cell-scale noise in f (exploratory; B light loss = 0, drawn at 1e-12)')
    ax[1].legend(fontsize=7, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'c2_edges_and_noise.png'))
    plt.close(fig)


def wave2d():
    if not os.path.exists(os.path.join(RES, 't6.json')):
        return
    m, r, s = load('t6_mass.json'), load('t6_rays.json'), load('t6.json')
    G = TH.WAVE2D
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = [e['t'] for e in m['log']]
    ax[0].plot([-G['X'] + 2*tt for tt in t], [-(e['qy'] - m['log'][0]['qy'])/e['qx']*1e3 for e in m['log']], color=COL['A'], marker='o', ms=3, label='wave packet')
    ax[0].plot([G['X']], [s['defl_bundle']*1e3], marker='s', ms=9, mfc='none', color=PS.INK, lw=0, label='ray bundle of own dispersion (end)')
    ax[0].set_xlabel('x of the packet (cells); mass at x = 0, b = %d' % G['b'])
    ax[0].set_ylabel('turn towards the mass (mrad)')
    ax[0].set_title('Rule A in 2D: deflection of a wave packet')
    ax[0].legend()
    d = np.load(os.path.join(RES, 't6_mass_density.npy'))
    ax[1].imshow(d.T, origin='lower', aspect='auto', cmap='Blues', extent=[0, G['Lx'], G['b'] - G['Ly']/2, G['b'] + G['Ly']/2])
    ax[1].grid(False)
    ax[1].set_xlabel('x in the moving window (cells)')
    ax[1].set_ylabel('y (cells)')
    ax[1].set_title('Density at the end (norm kept to %.0e)' % s['norm_dev'])
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, 'c2_wave2d_bending.png'))
    plt.close(fig)


if __name__ == '__main__':
    speed_tick()
    light()
    gravimeter()
    edges()
    wave2d()
    print(sorted(os.listdir(PLOTS)))
