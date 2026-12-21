"""Plots for Plan L (reads results/*.json; writes plots/composite_*.png)."""
import json
import math
import os

import numpy as np

import plotstyle as PS
from matplotlib.ticker import NullFormatter
from plotstyle import plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES, OUT = os.path.join(HERE, 'results'), os.path.join(HERE, 'plots')
PS.apply()
C = PS.SERIES
load = lambda n: json.load(open(os.path.join(RES, n + '.json')))


def fall_ratio():
    d = load('l1')
    rows = d['rows']
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.6))
    for ax, world, ttl in ((axs[0], 'coin', 'Coin world (hop unslowed): only the unslowed bond falls right'), (axs[1], 'A', 'World A (staggered coin): no power of f works')):
        for n in (0, 1, 2):
            for phi, ls, mk in ((0.6, '-', 'o'), (0.9, '--', 's')):
                r = sorted((b for b in rows if b['world'] == world and b['n'] == n and b['phi'] == phi), key=lambda b: b['m'])
                ax.plot([b['m'] for b in r], [b['R'] for b in r], ls=ls, marker=mk, color=C[n], label=f'bond phase x f^{n}, phi = {phi}')
        ax.axhline(1, color=PS.INK, lw=1)
        ax.set_xscale('log')
        ax.set_xticks([0.025, 0.05, 0.1, 0.2])
        ax.set_xticklabels(['0.025', '0.05', '0.1', '0.2'])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel('walker mass m (per tick)')
        ax.set_title(ttl, fontsize=9)
    axs[0].set_ylabel('fall of the bound pair / fall of a free walker')
    h, l = axs[0].get_legend_handles_labels()
    sc = d['post_hoc']['A_scan']
    for i, U in enumerate(sorted({r['U'] for r in sc}, reverse=True)):
        r = sorted((x for x in sc if x['U'] == U), key=lambda x: x['m'])
        axs[2].plot([x['m']/U for x in r], [x['R'] for x in r], marker='o', color=C[3 + i], label=f'U = {U:g}')
    axs[2].axhline(1, color=PS.INK, lw=1)
    axs[2].set_xscale('log')
    axs[2].set_xlabel('m / U')
    axs[2].set_title('World A, unslowed bond (phi = 0.6): R depends on m / U', fontsize=9)
    axs[2].legend(loc='lower right')
    fig.suptitle('L2-L3  Does a bound pair fall like a single walker?  (band derivatives, U = 0.02)', x=0.01, ha='left', fontweight='bold')
    fig.legend(h, l, loc='lower left', bbox_to_anchor=(0.04, 0.0), ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(os.path.join(OUT, 'composite_fall_ratio.png'))
    plt.close(fig)


def inertia():
    g = load('l1')['gravity_off']
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for i, (bond, phi, lab) in enumerate((('opp', 0.6, 'opposite-mover bond, phi = 0.6'), ('opp', 0.9, 'opposite-mover bond, phi = 0.9'), ('all', 0.6, "K4's bond (all mover pairs), phi = 0.6"))):
        r = sorted((b for b in g if b['bond'] == bond and b['phi'] == phi), key=lambda b: b['m'])
        ax.loglog([b['m'] for b in r], [abs(b['lorentz'] - 1) for b in r], marker='o', color=C[i], label=lab)
    ax.axhline(3e-3, color=PS.INK2, lw=1, ls='--')
    ax.text(0.026, 3.3e-3, 'registered limit at m = 0.1 (phi = 0.6)', fontsize=7, color=PS.INK2)
    ax.set_xticks([0.025, 0.05, 0.1, 0.2])
    ax.set_xticklabels(['0.025', '0.05', '0.1', '0.2'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('walker mass m (per tick)')
    ax.set_ylabel('| inertia / energy - 1 |  of the bound pair, gravity off')
    ax.set_title('L1  Is the bound pair a valid particle (inertia = energy)?')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'composite_inertia.png'))
    plt.close(fig)


def wave():
    d = load('l3')
    g = 2e-5
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for i, r in enumerate(d['rows']):
        t = np.array(r['t'])
        ax.plot(t[::2], np.array(r['fall'])[::2], 'o', color=C[i], ms=4, label=f"wave, bond phase x f^{r['n']}")
        ax.plot(t, 0.5*r['a_band']*g*t*t, color=C[i], lw=1.2, label=f"band derivatives (R = {r['R_band']:.4f}; wave {r['R_wave']:.4f})")
    t = np.array(d['rows'][0]['t'])
    ax.plot(t, 0.5*d['a_free']*g*t*t, color=PS.INK, lw=1, ls='--', label='free walker')
    ax.set_xlabel('ticks')
    ax.set_ylabel('fall of the pair (cells, gravity-off run subtracted)')
    ax.set_title('L5  Wave run against band derivatives (coin world, m = 0.2)')
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'composite_wave.png'))
    plt.close(fig)


def stay():
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    d, d2 = load('l2'), load('l2b')
    r = [b for b in d['rows'] if b['rule'] == 'cross' and b['phi'] == 0.6 and abs(b['U'] - 0.02) < 1e-9]
    axs[0].plot([b['m'] for b in r if not b['primary']], [b['e'] for b in r if not b['primary']], 'o', color=C[1], label='other states bound at the contact')
    axs[0].plot([b['m'] for b in r if b['primary']], [b['e'] for b in r if b['primary']], 'o', color=C[0], ms=7, label='primary state (largest low-band share)')
    axs[0].axhline(math.cos(0.3), color=PS.INK2, lw=1, ls='--')
    axs[0].text(0.026, math.cos(0.3) - 0.004, 'continuum bound state, cos(phi/2)', fontsize=7, color=PS.INK2)
    axs[0].set_xscale('log')
    axs[0].set_xticks([0.025, 0.05, 0.1, 0.2])
    axs[0].set_xticklabels(['0.025', '0.05', '0.1', '0.2'])
    axs[0].xaxis.set_minor_formatter(NullFormatter())
    axs[0].set_xlabel('walker mass m (per tick)')
    axs[0].set_ylabel('E / 2mf of states in the gap')
    axs[0].set_title("World S, 'cross' bond, phi = 0.6: the gap holds several bound states", fontsize=9)
    axs[0].legend(loc='lower right', fontsize=7)
    n_out = 0
    for i, (dd, lab) in enumerate(((d, 'world S (partner band at pi)'), (d2, 'world S2 (partner band at 2 pi/3)'))):
        p = [b for b in dd['rows'] if b['primary']]
        ins = [b for b in p if 0 <= b['lorentz'] <= 3 and -1 <= b['R'] <= 2]
        n_out += len(p) - len(ins)
        axs[1].plot([b['lorentz'] for b in ins if b['min_overlap'] >= 0.98], [b['R'] for b in ins if b['min_overlap'] >= 0.98], 'o', color=C[i], label=lab + ', followed reliably')
        axs[1].plot([b['lorentz'] for b in ins if b['min_overlap'] < 0.98], [b['R'] for b in ins if b['min_overlap'] < 0.98], 'o', mfc='none', color=C[i], label=lab + ', state not stable under small steps')
    c = [b for b in load('l1')['rows'] if b['world'] == 'coin' and b['n'] == 0]
    axs[1].plot([b['lorentz'] for b in c], [b['R'] for b in c], 's', color=PS.INK, ms=4, label='coin world, unslowed bond (8 runs)')
    axs[1].set_xlim(0, 3)
    axs[1].set_ylim(-1, 2)
    axs[1].set_xlabel('inertia x f^4 / energy   (1 for a valid particle)')
    axs[1].set_ylabel('fall of the pair / fall of a free walker   (1 = universal)')
    axs[1].set_title(f'Primary states of worlds S and S2 at their candidate power ({n_out} off scale)', fontsize=9)
    axs[1].legend(loc='lower right', fontsize=7)
    fig.suptitle('L4  Mover-preserving stay-amplitude hop: no clean composite in either construction', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'composite_stay.png'))
    plt.close(fig)


def eotvos():
    d = load('l4')
    mref = d['universal']['m_ref']
    g = lambda world, n: next(o for o in d['rows'] if o['world'] == world and o['n'] == n and o['m'] == mref)
    dbeta = 8.5e-4
    items = [(f'coin world, bond x f (m = {mref})', abs(g('coin', 1)['eta_TiPt']), C[1]), (f'coin world, bond x f^2 (m = {mref})', abs(g('coin', 2)['eta_TiPt']), C[2]),
             (f'world A, bond x f (m = {mref})', abs(g('A', 1)['eta_TiPt']), C[4]),
             (f'coin world, bond unslowed: lattice residual at m = {mref}', abs(g('coin', 0)['eta_TiPt']), C[0]),
             ('same, extrapolated to a Planck-size cell (m = 8e-20)', abs(d['universal']['slope'])*(8e-20/mref)**d['universal']['exponent']*dbeta, C[0])]
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    for i, (lab, v, col) in enumerate(items):
        ax.barh(i, v, color=col, height=0.6)
        ax.text(v*1.4, i, f'{v:.1e}', va='center', fontsize=8)
    ax.axvline(d['universal']['sigma'], color=PS.INK, lw=1, ls='--')
    ax.text(d['universal']['sigma']*1.5, -0.42, 'MICROSCOPE 1 sigma', fontsize=8, va='center', bbox=dict(fc='white', ec='none', pad=1))
    ax.set_xscale('log')
    ax.set_xlim(1e-22, 1)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([x[0] for x in items])
    ax.invert_yaxis()
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('|eta(Ti, Pt)| implied: slope x 8.5e-4 difference in binding fraction')
    ax.set_title('L6  What each bond rule would mean for a Ti-Pt free-fall test')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'composite_eotvos.png'))
    plt.close(fig)


for fn in (fall_ratio, inertia, wave, stay, eotvos):
    try:
        fn()
        print('ok', fn.__name__)
    except Exception as e:                                   # a missing result file must not stop the other plots
        print('FAILED', fn.__name__, repr(e))
