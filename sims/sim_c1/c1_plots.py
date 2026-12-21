"""Plots for the C1 test.  Run after run_sources.py, c1_analyse.py and c1_extrapolate.py.  -> plots/*.png"""
import json
import math
import os

import numpy as np

import plotstyle
from plotstyle import SERIES, INK, INK2
import matplotlib.pyplot as plt

import c1_extrapolate as X
import c1_thresholds as TH
from c1_inputs import V

HERE = os.path.dirname(os.path.abspath(__file__))
plotstyle.apply()


def load():
    d = json.load(open(os.path.join(HERE, 'results', 'sources.json')))
    s = np.load(os.path.join(HERE, 'results', 'series.npz'))
    return d['runs'], s


def series(s, r, key):
    return s[f"{r['name']}|{r['seed']}|{key}"]


def fig_growth(runs, s):
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.6))
    by = lambda n: [r for r in runs if r['name'] == n]
    # (i)
    a = ax[0, 0]
    rs = by('main_t00')
    for i, r in enumerate(rs):
        a.plot(series(s, r, 't'), series(s, r, 'e_00'), color=SERIES[0], lw=1.5, alpha=0.55 + 0.2 * i,
               label='box, 3 seeds' if i == 0 else None)
    t = np.linspace(0, TH.T_RUN, 10)
    a.plot(t, 2 * math.pi * rs[0]['nk'] * t, color=INK, lw=1.2, ls='--', label='reviewer: 2 pi S n_k t')
    a.set_title('(i) T00-only record: energy grows at the estimated rate')
    a.set_ylabel('energy density (box units)')
    a.legend()
    # (ii)
    a = ax[0, 1]
    r = by('main_white_m')[0]
    sel = series(s, r, 'driven') & (series(s, r, 't') < TH.T_RUN - 2)     # stop before the switch-off transient
    t = series(s, r, 't')[sel]
    for k, (key, lab) in enumerate((('e_pos', 'sum of ten positive energies'), ('e_gr', 'GR-like form'),
                                    ('e_tt', 'tensor (TT) part'), ('e_00', 'scalar tally alone'))):
        a.plot(t, series(s, r, key)[sel], color=SERIES[k], label=lab)
    a.set_title('(ii) conserved, white M_ij: tensor waves at ~4x the scalar rate')
    a.legend()
    # (iii)
    a = ax[1, 0]
    r = by('main_breathing')[0]
    sel = series(s, r, 'driven') & (series(s, r, 't') < TH.T_RUN - 2)     # stop before the switch-off transient
    t = series(s, r, 't')[sel]
    for k, (key, lab) in enumerate((('e_pos', 'sum of ten positive energies'), ('e_gr', 'GR-like form'),
                                    ('e_tt', 'tensor (TT) part'), ('e_00', 'scalar tally alone'))):
        a.plot(t, series(s, r, key)[sel], color=SERIES[k], label=lab)
    a.set_title('(iii) conserved breathing burns: no tensor waves, GR-like energy ~0')
    a.set_xlabel('time (cells / c)')
    a.set_ylabel('energy density (box units)')
    a.legend()
    # (iv)
    a = ax[1, 1]
    r0 = by('main_t00')[0]
    a.plot(series(s, r0, 't'), series(s, r0, 'e_00'), color=SERIES[0], label='no averaging')
    for k, tau in enumerate(TH.TAUS):
        r = by(f'tavg_{tau:g}')[0]
        t = series(s, r, 't')
        a.plot(t, series(s, r, 'e_00'), color=SERIES[k + 1], label=f'running mean over {tau:g}')
        a.plot(t, 2 * math.pi * r['nk'] * t, color=INK, lw=0.9, ls='--', label='2 pi S n_k(tau) t' if k == 0 else None)
    a.set_yscale('log')
    a.set_ylim(1e-2, 20)
    a.set_title('(iv) time-averaged record: rate falls as the n_k ratio')
    a.set_xlabel('time (cells / c)')
    a.legend(loc='lower right')
    fig.suptitle('Ten-tally wave layer driven by a random burn record, 64^3 periodic box, R0 = 1.5 cells, no damping',
                 x=0.01, ha='left', fontsize=11, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(HERE, 'plots', 'c1_energy_growth.png'))
    plt.close(fig)


def fig_scalings():
    v = json.load(open(os.path.join(HERE, 'results', 'verdicts.json')))
    rows = v['scalings']['rows']
    names = [('main', 'N=64, R0=1.5, S=1 (3 seeds)'), ('scale_R0=1', 'R0 = 1'), ('scale_R0=2', 'R0 = 2'),
             ('scale_N=32', 'box N = 32'), ('scale_N=48', 'box N = 48'), ('scale_S=4', 'S x 4'),
             ('poisson_empty', 'click record (Poisson), b dt = 0.05'), ('poisson_b=4x', 'click record, floor rate x 4')]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    y = np.arange(len(names))[::-1]
    ax.axvspan(1 - TH.SCALING_TOL, 1 + TH.SCALING_TOL, color='#e7e7e7', lw=0, label='pre-registered +-5%')
    ax.axvline(1, color=INK, lw=1)
    vals = [rows[k]['ratio'] for k, _ in names]
    errs = [rows[k].get('sem', 0) if rows[k].get('sem', 0) == rows[k].get('sem', 0) else 0 for k, _ in names]
    ax.errorbar(vals, y, xerr=errs, fmt='o', color=SERIES[0], ms=6, lw=1.5, capsize=3, label='box (mean of seeds; bar = scatter expected from the mode count)')
    for yy, val in zip(y, vals):
        ax.annotate(f'{val:.3f}', (1.062, yy), va='center', color=INK, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([n for _, n in names])
    ax.set_xlim(0.92, 1.08)
    ax.set_xlabel('measured energy rate / (2 pi S n_k)')
    ax.set_title('Source (i): the rate follows S and R0^-3 and ignores box size')
    ax.grid(axis='y', visible=False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'plots', 'c1_scalings.png'))
    plt.close(fig)


def fig_spectrum():
    ext = json.load(open(os.path.join(HERE, 'results', 'extrapolate.json')))
    ver = json.load(open(os.path.join(HERE, 'results', 'verdicts.json')))
    f = np.logspace(-9, 14, 600)
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    pts = ext['points']
    styles = ['-', '--']
    for (name, r0, lam), ls in zip(pts, styles):
        o1 = np.array([X.omega(x, r0, lam) for x in f])
        k = 2 * math.pi * f / X.C
        o2 = o1 * 4 * (k * r0) ** 4 * ver['white_tt_abs']['value']
        tag = f'R0 = {r0:.1e} m, lambda = {lam:.1e} /s'
        ax.plot(f, o1, color=SERIES[0], ls=ls, label=f'(i) T00-only, {tag}')
        ax.plot(f, o2, color=SERIES[1], ls=ls, label=f'(ii) white M_ij, tensor part, {tag}')
    ax.plot([20, 291.6], [V['LVK_O3_A3'] * (20 / 25) ** 3, V['LVK_O3_A3'] * (291.6 / 25) ** 3], color=INK, lw=2.5)
    ax.annotate('LIGO-Virgo-KAGRA O3 limit\n3.9e-10 at 25 Hz (f^3), black bar', (30, 2e-19), color=INK, fontsize=8)
    ax.plot([1 / X.YEAR], [ext['omega_nanograv']], marker='s', ms=7, color=INK, ls='none')
    ax.annotate('NANOGrav 15 yr (signal seen)', (1.2e-7, ext['omega_nanograv'] / 3), color=INK, fontsize=8)
    ax.axhline(1, color=INK2, lw=0.8, ls=':')
    ax.annotate('critical density', (3e-9, 8), color=INK2, fontsize=8)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_ylim(1e-40, 1e32)
    ax.set_xlabel('frequency today [Hz]')
    ax.set_ylabel('Omega(f): wave energy per log frequency / critical, after 13.8 Gyr')
    ax.set_title('Radiated spectrum: the bulk sits near c/R0; the 25 Hz limit is met only at large R0^3 lambda')
    ax.legend(loc='upper left', fontsize=7.5)
    ax.annotate('(iii) breathing burns: no tensor waves at any frequency', (1e2, 1e-37), color=INK, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'plots', 'c1_spectrum.png'))
    plt.close(fig)


def fig_window():
    m = np.load(os.path.join(HERE, 'results', 'repair_a_map.npz'))
    lR, lL, left = m['lR'], m['lL'], m['left']
    U, O25, tg = m['U'], m['O25'], m['tmin_gaussian']
    tau_max = float(m['tau_max'])
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    Z = np.where(left, np.log10(U), np.nan).T
    im = ax.pcolormesh(lR, lL, Z, cmap='Blues', shading='nearest')
    cb = fig.colorbar(im, ax=ax)
    cb.set_label('log10 (wave energy / critical after 13.8 Gyr), source (i)')
    band_ok = np.where(left, (O25 < V['LVK_O3_A3']).astype(float), np.nan).T
    ax.contour(lR, lL, np.where(left, np.log10(O25 / V['LVK_O3_A3']), np.nan).T, levels=[0], colors=[SERIES[1]], linewidths=2)
    rep = np.where(left, np.log10(np.maximum(tg, 1e-300) / tau_max), np.nan).T
    ax.contour(lR, lL, rep, levels=[0], colors=[INK], linewidths=2, linestyles='--')
    ax.plot([], [], color=SERIES[1], lw=2, label='Omega(25 Hz) = LIGO-Virgo-KAGRA limit (passes above the line)')
    ax.plot([], [], color=INK, lw=2, ls='--', label=f'time-averaging (Gaussian kernel) possible with tau < {tau_max:.0e} s (above the line)')
    ax.set_xlabel('log10 R0 [m]')
    ax.set_ylabel('log10 lambda [1/s]')
    ax.set_xlim(-8.6, -4.2)
    ax.set_ylim(-33, -11)
    ax.set_title('Regime-G window: the T00-only record over-closes the universe everywhere in it')
    ax.legend(loc='lower left', fontsize=7.5)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'plots', 'c1_window.png'))
    plt.close(fig)


if __name__ == '__main__':
    runs, s = load()
    fig_growth(runs, s)
    fig_scalings()
    fig_spectrum()
    fig_window()
    print('plots: c1_energy_growth.png, c1_scalings.png, c1_spectrum.png, c1_window.png')
