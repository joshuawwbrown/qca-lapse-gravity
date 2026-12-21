"""Plots from results/window.json and results/burn_tests.json -> plots/*.png"""
import json
import math
import os

import numpy as np

import plotstyle as ps
from plotstyle import plt, SERIES, INK, INK2, AXIS

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
ps.apply()
Wn = json.load(open('results/window.json'))
Tt = json.load(open('results/burn_tests.json'))
D = Tt['data']
FILL = '#eef3f9'


def window_plot():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.8))
    panels = [('window_P', 'Burns only where mass is (regime P)', 'informative burns per nucleon per second, s1'),
              ('window_G', 'With a vacuum burn floor (regime G, CSL-like)', 'collapse-rate equivalent, lambda [1/s]')]
    for ax, (key, title, yl) in zip(axes, panels):
        win = Wn[key]
        r0 = np.array([w['R0'] for w in win])
        lo = np.array([w['lo'] for w in win])
        names = []
        for w in win:
            for n in w['all_hi']:
                if n not in names:
                    names.append(n)
        hi_min = np.array([w['hi'] for w in win])
        ok = hi_min > lo
        ax.fill_between(r0, lo, hi_min, where=ok, color=FILL, lw=0, label='allowed')
        ax.plot(r0, lo, color=INK, lw=2.2, label='lower: burn noise in gravity (LISA Pathfinder)')
        for i, n in enumerate(names):
            xs = [w['R0'] for w in win if n in w['all_hi']]
            ys = [w['all_hi'][n] for w in win if n in w['all_hi']]
            ax.plot(xs, ys, color=SERIES[i % len(SERIES)], lw=1.8, label='upper: ' + n)
        ax.axvline(52e-6, color=INK2, lw=1, ls=':')
        ax.text(45e-6, 0.97, '1/r$^2$ tested\ndown to 52 um', color=INK2, fontsize=7.5, ha='right', va='top',
                transform=ax.get_xaxis_transform())
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('blur length R0 [m]')
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.5)
        ax.set_ylim(lo.min() / 30, max(1e2, hi_min.max() * 1e4))
    fig.suptitle('Allowed window for "random T burns drive gravity": coherence and heating cap the burn strength from above, '
                 'gravity noise from below', fontsize=10, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig('plots/window.png')
    plt.close(fig)


def _hist(ax, h, color, label, step):
    ks = sorted(int(k) for k in h)
    n = sum(h.values())
    xs = [k * step for k in ks]
    ax.step(xs, [h[str(k)] / n for k in ks], where='mid', color=color, lw=1.8, label=label)


def nosignal_plot():
    S = D['b1a_sampled']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, upd, title in ((axes[0], True, 'Burn posts a board entry (the rule): same law'),
                           (axes[1], False, 'Ablation, no amplitude update: Bob can tell')):
        _hist(ax, S['hist'][repr(('ts', 'never', None, upd))], SERIES[0], 'Alice never settles', 0.1)
        _hist(ax, S['hist'][repr(('ts', 'settle', 2, upd))], SERIES[1], 'Alice settles at tick 2', 0.1)
        ax.set_title(title)
        ax.set_xlabel("Bob's meter reading (1 = whole mass at his site)")
        ax.legend(loc='upper right')
        p = S['chi2_p'] if upd else S['chi2_p_ablation']
        ax.text(0.02, 0.95, f'chi-square p = {p:.2g}', transform=ax.transAxes, va='top', color=INK2, fontsize=8)
    axes[0].set_ylabel('fraction of runs')
    fig.suptitle(f"Bob's gravity meter (13 cells, 12 ticks, read noise) before any light from Alice can arrive; "
                 f"{sum(S['hist'][repr(('ts', 'never', None, True))].values())} runs per curve", fontsize=10, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig('plots/nosignalling_meter.png')
    plt.close(fig)


def tradeoff_plot():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    for i, (tag, pts) in enumerate(D['b2_sampled'].items()):
        b, s = [float(x.split('=')[1]) for x in tag.split(',')]
        ks = np.arange(0, 41)
        bc = math.sqrt((b + s) * b) + math.sqrt((1 - b - s) * (1 - b))
        ax.plot(ks, bc ** (2 * ks), color=SERIES[i], lw=1.6, label=f'{tag}: back-action prediction')
        ax.errorbar([p['K'] for p in pts], [p['V_sampled'] for p in pts], yerr=[2 * p['sV'] for p in pts],
                    fmt='o', color=SERIES[i], ms=5, mec='white', mew=1, capsize=2)
    ax.set_xlabel('hold time K [ticks]')
    ax.set_ylabel('fringe visibility V')
    ax.set_title('Interference lost to burns (points: engine, 2 s.e.)')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='upper right')
    ax = axes[1]
    th = np.linspace(0, math.pi / 2, 200)
    ax.plot(np.sin(th), np.cos(th), color=INK, lw=1.4, label='limit D$^2$ + V$^2$ = 1')
    for i, (tag, vs) in enumerate(D['b2_exact'].items()):
        ax.plot([v['D_records'] for v in vs], [v['V_engine'] for v in vs], 'o', color=SERIES[i], ms=6, mec='white',
                mew=1, label=f'best meter, {tag} (K=0..4)')
    ax.plot([m['D_meter'] for m in D['b2_meter']], [m['V_ref'] for m in D['b2_meter']], 's', color=SERIES[4], ms=7,
            mec='white', mew=1, label='5-cell noisy meter (sampled)')
    a = D['b2_ablation']
    ax.plot([a['D']], [a['V']], 'X', color=INK, ms=9, mec='white', mew=1, label='ablation: no amplitude update')
    ax.annotate('outside the limit:\nreads which-branch,\nfringes untouched', (a['D'], a['V']), xytext=(12, -6),
                textcoords='offset points', fontsize=7.5, color=INK2, ha='left', va='top')
    ax.set_xlabel('how well the gravity meter tells the branches apart, D')
    ax.set_ylabel('fringe visibility V')
    ax.set_title('The trade-off: gravity information costs coherence')
    ax.set_xlim(-0.03, 1.25)
    ax.set_ylim(-0.03, 1.08)
    ax.set_aspect('equal')
    ax.legend(loc='lower left', fontsize=7)
    fig.tight_layout()
    fig.savefig('plots/visibility_tradeoff.png')
    plt.close(fig)


def experiment_plot():
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    k = Wn['asd_coeff_fm']
    x = np.logspace(1, 14, 100)
    ax.plot(x, k * np.sqrt(x), color=SERIES[0], lw=2, label='gravity-noise floor the rule then requires')
    ax.axhline(1.74, color=INK, lw=1.4, ls='--', label='LISA Pathfinder measured floor, 1.74')
    for e in Wn['experiments']:
        ax.plot([e['Ntau']], [e['floor_needed_fm']], 'o', color=SERIES[1], ms=7, mec='white', mew=1)
        nm = e['name'].split(' [')[0]
        ax.annotate(nm, (e['Ntau'], e['floor_needed_fm']), xytext=(6, -11), textcoords='offset points', fontsize=7.5, color=INK2)
    ax.plot([], [], 'o', color=SERIES[1], ms=7, mec='white', mew=1, label='experiments (done or proposed)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('demonstrated coherence, N x tau [nucleon seconds], superposition wider than R0')
    ax.set_ylabel('differential acceleration noise [fm s$^{-2}$ Hz$^{-1/2}$]')
    ax.set_title('Regime P: more coherence shown means more gravity noise required')
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig('plots/experiment_tradeoff.png')
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs('plots', exist_ok=True)
    window_plot()
    nosignal_plot()
    tradeoff_plot()
    experiment_plot()
    print('wrote', sorted(os.listdir('plots')))
