"""Plots for the Dec 14 round, drawn from the files in results/ (run the tests first).  Tables: results/t*.txt.
Colours: the shared categorical order of plotstyle.py (first four checked with the dataviz validator: all pass;
three are below 3:1 contrast on white, so every series also has its own marker and a legend or direct label)."""
import json
import math
import os

import numpy as np

import plotstyle as PS
import d14_inputs as IN

plt = PS.plt
PS.apply()
HERE = os.path.dirname(os.path.abspath(__file__))
RES, PLOTS = os.path.join(HERE, 'results'), os.path.join(HERE, 'plots')
C = PS.SERIES
J = lambda n: json.load(open(os.path.join(RES, n)))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, name))
    plt.close(fig)
    print('wrote', os.path.join(PLOTS, name))


def t2():
    d = J('t2.json')
    rules = ['config', 'amp', 'queue', 'reflect']
    labels = ['blocking,\nper configuration', 'blocking,\nkeyed on the cell', 'queue\n(stored)', 'reflect\n(extra)']
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw=dict(width_ratios=[1.5, 1]))
    x = np.arange(4)
    bob = [d['verdict'][r]['bob_shift'] for r in rules]
    ali = [d['verdict'][r]['alice_shift'] for r in rules]
    ax[0].bar(x - 0.19, bob, 0.34, color=C[0], label="Bob's result moves when a cell on Alice's side stops")
    ax[0].bar(x + 0.19, ali, 0.34, color=C[1], label="Alice's photon moves with Bob's choice of basis")
    for i in range(4):
        for dx, v in ((-0.19, bob[i]), (0.19, ali[i])):
            ax[0].text(i + dx, v + 0.012, f'{v:.1f}' if v else '0', ha='center', color=PS.INK, fontsize=8)
    ax[0].set_xticks(x, labels)
    ax[0].set_ylim(0, 0.68)
    ax[0].set_ylabel('largest shift of a probability')
    ax[0].set_title('Two-time-bin pair and a stopped cell: any shift above 1e-9 is a signal')
    ax[0].legend(loc='upper right')
    ax[0].grid(axis='x', visible=False)
    Ts = ['0.5', '0.6', '0.8']
    xs = np.arange(3)
    ax[1].bar(xs - 0.19, [d['splitter'][T]['stored'] for T in Ts], 0.34, color=C[0], label='stored rule (no cap)')
    ax[1].bar(xs + 0.19, [d['splitter'][T]['one_at_a_time'] for T in Ts], 0.34, color=C[1], label='cell takes one packet per tick')
    for i, T in enumerate(Ts):
        ax[1].text(i - 0.19, d['splitter'][T]['stored'] + 0.012, f"{d['splitter'][T]['stored']:.2f}", ha='center', fontsize=8)
        ax[1].text(i + 0.19, d['splitter'][T]['one_at_a_time'] + 0.012, f"{d['splitter'][T]['one_at_a_time']:.2f}", ha='center', fontsize=8)
    ax[1].set_xticks(xs, [f'T = {T}' for T in Ts])
    ax[1].set_ylim(0, 0.9)
    ax[1].set_ylabel('P(one photon in each detector)')
    ax[1].set_title('Two photons on one splitter')
    ax[1].legend(loc='upper left')
    ax[1].grid(axis='x', visible=False)
    save(fig, 'd14_t2_blocking.png')


def t1():
    d = J('t1.json')
    cur = np.load(os.path.join(RES, 't1_curves.npz'))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
    rows = IN.WINDOW_ROWS
    R0 = np.array([r[0] for r in rows])
    ax[0].fill_between(R0, [r[1] for r in rows], [r[2] for r in rows], color=PS.GRID, label='stored regime-G window (rows of sim_c1)')
    rr = np.geomspace(1e-8, 4.2e-5, 50)
    ax[0].plot(rr, IN.V['LPF_EDGE']/rr**3, color=PS.INK2, lw=1.2, ls='--', label='LISA Pathfinder edge, slope -3')
    r3l = d['d']['monopole']['natural_r3l']
    ax[0].plot(rr, r3l/rr**3, color=C[0], marker='o', markevery=8, label='monopole (T-split) blips of Planck size, slope -3')
    qn = d['d']['breathing']['q_needed']['best corner']
    lam_b = 1.8e-14*(rr/4.2e-5)
    ax[0].plot(rr, lam_b, color=C[1], marker='s', markevery=8, label=f'breathing blips, slope +1, IF each moved {qn:.0f} kg s')
    ax[0].set_xscale('log'); ax[0].set_yscale('log')
    ax[0].set_xlabel('blur length R0 [m]'); ax[0].set_ylabel('lambda [1/s]')
    ax[0].set_title('Where insertion blips fall in the (R0, lambda) plane')
    ax[0].legend(loc='lower left', fontsize=7)
    ax[0].set_ylim(1e-31, 1e-9)
    ax[0].text(0.03, 0.97, 'monopole line: wave energy >= 1e31 x critical (excluded)\nbreathing blips of Planck size: 54 decades too small in Q',
               transform=ax[0].transAxes, ha='left', va='top', fontsize=7.5, color=PS.INK)
    ax[1].loglog(cur['k'], cur['p_mono'], color=C[0], marker='o', label=f"monopole blips: k^{d['b']['posthoc']['slope_mono']:+.2f}")
    ax[1].loglog(cur['k'], cur['p_breath'], color=C[1], marker='s', label=f"breathing blips: k^{d['b']['posthoc']['slope_breath']:+.2f}")
    ax[1].set_xlabel('wavenumber k [1/cell]'); ax[1].set_ylabel('record power per blip')
    ax[1].set_title('Spectrum of the record (48^3 lattice, 16 realisations)')
    ax[1].legend(loc='lower right')
    save(fig, 'd14_t1_blips.png')


def t3():
    d = J('t3.json')
    cur = np.load(os.path.join(RES, 't3_curves.npz'))
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    us = [1.0, 1.5, 2.0, 3.0, 4.0, 8.0]
    for i, (p, mk) in enumerate(((3, 'o'), (4, 's'), (6, '^'))):
        ax[0].plot(us, [100*d['b']['rows'][f'{u},{p}']['shadow'] for u in us], color=C[i], marker=mk, label=f'p = {p}')
    e = IN.V['EHT_VLTI']
    ax[0].axhline(100*(e[0] + 2*e[2]), color=PS.INK2, lw=1.2, ls='--')
    ax[0].text(8, 100*(e[0] + 2*e[2]) + 0.4, 'EHT Sgr A*, 2-sigma upper edge', ha='right', fontsize=8, color=PS.INK2)
    ax[0].axhline(100*d['b']['exp']['shadow'], color=PS.INK2, lw=1.0, ls=':')
    ax[0].text(8, 100*d['b']['exp']['shadow'] - 1.4, 'exponential reading (no zero)', ha='right', fontsize=8, color=PS.INK2)
    ax[0].set_ylim(2, 22)
    ax[0].set_xscale('log'); ax[0].set_xticks(us, [str(u) for u in us]); ax[0].minorticks_off()
    ax[0].set_xlabel('U* (clock stops where GM/c^2 r = U*)'); ax[0].set_ylabel('shadow size against Schwarzschild [%]')
    ax[0].set_title('Shadow with a true zero'); ax[0].legend()
    t = cur['t']
    ax[1].plot(t, cur['y_free'], color=C[0], label='no mirror (clock never stops)')
    ax[1].plot(t, cur['y_wall'], color=C[1], lw=1.4, label='mirror at r* = 1/2 (U* = 2)')
    ax[1].set_xlim(15, 160); ax[1].set_ylim(-0.4, 0.45)
    w = d['d']['wall_run']
    ax[1].annotate(f"first echo {w['delay_first_peaks_posthoc']:.1f} GM/c^3\nafter the prompt ringdown", xy=(55, 0.02), xytext=(75, 0.3), fontsize=8,
                   arrowprops=dict(arrowstyle='-', color=PS.INK2))
    ax[1].set_xlabel('time [GM/c^3]'); ax[1].set_ylabel('wave at the observer')
    ax[1].set_title('Ringdown, operator A, l = 2'); ax[1].legend(loc='lower right')
    runs = d['e']['runs']
    ax[2].loglog([r['k0'] for r in runs], [r['tau_eikonal'] for r in runs], color=PS.INK2, lw=1.2, ls='--', label='eikonal, turning point at f^2 = sin k0')
    ax[2].loglog([r['k0'] for r in runs], [r['tau'] for r in runs], color=C[0], marker='o', ls='none', label='rule A walk, measured')
    ax[2].set_xlabel('wavenumber k0 [1/cell]'); ax[2].set_ylabel('round trip into the ramp [ticks]')
    ax[2].set_title('Light turned back before the stopped cells'); ax[2].legend()
    save(fig, 'd14_t3_truezero.png')


def t4():
    d = J('t4.json')
    cur = np.load(os.path.join(RES, 't4_curves.npz'))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    loads = [r['load'] for r in d['posthoc_tally_stop']]
    ll = np.geomspace(0.5, 8, 100)
    ax[0].plot(ll, np.where(ll <= 1, 1.0, 1 - (1 - 1/np.maximum(ll, 1))**1.5), color=PS.INK2, lw=1.2, ls='--', label='obstacle formula 1 - (1 - 1/load)^1.5')
    ax[0].plot(loads, [r['pull_over_content'] for r in d['rows'] if r['rule'] == 'debt'], color=C[0], marker='o', label='debt rule (billed while stopped)')
    ax[0].plot(loads, [r['pull_over_content'] for r in d['rows'] if r['rule'] == 'payg'], color=C[1], marker='s', ls='none', markersize=9, markerfacecolor='none',
               label='stop when the T LEVEL runs out (never happens)')
    ax[0].plot(loads, [r['pull_over_content'] for r in d['posthoc_tally_stop']], color=C[2], marker='^', label='stop when the TALLY reaches U* (post hoc)')
    ax[0].set_xscale('log'); ax[0].set_xticks(loads, [str(x) for x in loads]); ax[0].minorticks_off()
    ax[0].set_ylim(0, 1.12)
    ax[0].set_xlabel('load (content of the core / content that brings the centre to the stop)'); ax[0].set_ylabel('pull / content')
    ax[0].set_title('Does a stopped core pull in proportion to what it holds?'); ax[0].legend(loc='lower left', fontsize=7.5)
    r = np.arange(80) + 0.5
    for i, (ld, mk) in enumerate(((2.0, 'o'), (8.0, 's'))):
        ax[1].plot(r, cur[f'payg_tally_{ld}_tally'], color=C[i], marker=mk, markevery=6, label=f'tally-stop, load {ld:.0f}')
    ax[1].plot(r, cur['debt_2.0_tally'], color=C[2], marker='^', markevery=6, label='debt rule, load 2')
    ax[1].axhline(1.0, color=PS.INK2, lw=1.0, ls=':'); ax[1].text(79, 1.04, 'U* (clock reading zero)', ha='right', fontsize=8, color=PS.INK2)
    ax[1].axvline(20, color=PS.AXIS, lw=1.0); ax[1].text(20.8, 2.02, 'edge of the core', fontsize=8, color=PS.INK2)
    ax[1].set_ylim(0, 2.2)
    ax[1].set_xlabel('radius [cells]'); ax[1].set_ylabel('time-averaged tally')
    ax[1].set_title('Tally profile'); ax[1].legend(loc='upper right', fontsize=7.5)
    save(fig, 'd14_t4_corepull.png')


def t5():
    d = J('t5.json')
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    fs = ['0.999', '0.99', '0.9']
    one = [1 - float(f)**4 for f in fs]
    ax[0].axhspan(0.9, 1.1, color=PS.GRID, label='registered band, 1 - f^4 within 10%')
    ax[0].axhline(1.0, color=PS.INK2, lw=1.2, ls='--')
    for i, (k, mk) in enumerate((('0.1', 'o'), ('0.05', 's'), ('0.025', '^'))):
        ax[0].semilogx(one, [d['a'][f][k]['ratio'] for f in fs], color=C[i], marker=mk, label=f'1D, one slip, k0 = {k}')
    ax[0].semilogx([1 - float(f)**4 for f in ('0.99', '0.9')], [d['e'][f]['ratio'] for f in ('0.99', '0.9')], color=C[3], marker='D', ls='none', markersize=7, markerfacecolor='none',
                   label='2D, wall of slips, k = 0.1')
    ax[0].set_ylim(0.88, 1.12)
    ax[0].set_xlabel('1 - f^4  (= 4 GM/c^2 r in a weak field)'); ax[0].set_ylabel('share of light turned back / (1 - f^4)')
    ax[0].set_title('One inserted cell under the staggered coin'); ax[0].legend(loc='lower left', fontsize=7.5)
    ff = np.linspace(0.7, 1, 100)
    ax[1].plot(ff, ff**2, color=C[0], label='+ - pattern: f^2 (rule A as tested)')
    ax[1].plot(ff, ff**4, color=C[1], label='f^4')
    ax[1].plot(ff, 2*ff**4 - 1, color=PS.INK2, lw=1.2, ls='--', label='my registered guess 2 f^4 - 1 (wrong)')
    fl = ['0.999', '0.99', '0.9', '0.7']
    ax[1].plot([float(f) for f in fl], [d['c'][f]['speed_doubled'] for f in fl], color=C[1], marker='s', ls='none', markersize=8, label='+ + - - pattern, exact Bloch speed')
    ax[1].plot([float(f) for f in fl], [d['c'][f]['speed_alternating'] for f in fl], color=C[0], marker='o', ls='none')
    ax[1].set_ylim(-0.1, 1.05)
    ax[1].set_xlabel('clock rate f'); ax[1].set_ylabel('speed of light [cells per step]')
    ax[1].set_title('After every cell has inserted a same-sign neighbour'); ax[1].legend(fontsize=7.5)
    save(fig, 'd14_t5_parity.png')


if __name__ == '__main__':
    for fn in (t2, t1, t3, t4, t5):
        fn()
