"""Plots for the state-machine round, from results/*.json and results/*_curves.npz -> plots/sm_*.png"""
import json
import os

import numpy as np

import plotstyle as PS
import sm_thresholds as TH
from sm_common import HERE, RES

PS.apply()
plt = PS.plt
C = PS.SERIES
PL = os.path.join(HERE, 'plots')
J = lambda n: json.load(open(os.path.join(RES, n + '.json')))


def t4():
    d = J('t4')
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
    names = ['label timers\n(queue)', 'occupancy-keyed\nA/B flag', 'whole-tick\ncell timer', 'stay amplitude\n(rescue)']
    keys = ['label', 'occ', 'whole', 'stay']
    sh = [max(d['timers'][k]['pol_shift'], d['timers'][k]['bin_shift']) for k in keys]
    ax[0].bar(names, sh, color=[C[2] if d['timers'][k]['passes'] else C[7] for k in keys])
    for i, k in enumerate(keys):
        n = d['timers'][k]['norm']
        ax[0].text(i, sh[i] + 0.02, f"shift {sh[i]:.2g}\nnorm$^2$ {n[0]:.0f} / {n[1]:.0f}", ha='center', fontsize=8)
    ax[0].set_ylim(0, 0.75)
    ax[0].set_ylabel('largest shift of a far-side marginal')
    ax[0].set_title('Timer variants: signalling and norm\n(green passes, red fails; limit 1e-9)')
    dk = ['amp', 'expect_wait', 'expect_reflect', 'record', 'record_noupdate']
    dn = ['amplitude\nform', 'expectation,\nstop = wait', 'expectation,\nstop = reflect', 'record\n(burn + update)', 'burn, no\nupdate']
    dv = [d['demand'][k] for k in dk]
    ax[1].bar(dn, dv, color=[C[2] if v <= 1e-9 else C[7] for v in dv])
    for i, v in enumerate(dv):
        ax[1].text(i, v + 0.02, f"{v:.2g}", ha='center', fontsize=8)
    ax[1].set_ylim(0, 1.15)
    ax[1].set_ylabel("largest shift of Bob's distribution")
    ax[1].set_title("Where a superposed packet's T demand is drawn")
    Ts = sorted(float(k) for k in d['hom'])
    ax[2].plot(Ts, [d['hom'][str(T)]['free'] for T in Ts], 'o-', color=C[0], label='no acceptance rule')
    ax[2].plot(Ts, [d['hom'][str(T)]['one'] for T in Ts], 's-', color=C[1], label="'armed' cell takes one at a time")
    tt = np.linspace(0.5, 0.8, 50)
    ax[2].plot(tt, (2*tt - 1)**2, color=PS.INK2, lw=1, ls='--', label='$(T-R)^2$ (identical bosons)')
    ax[2].set_xlabel('splitter transmission T')
    ax[2].set_ylabel('coincidence probability')
    ax[2].set_title('Two identical photons on a splitter cell')
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PL, 'sm_t4_quantum.png'))


def t2():
    d, z = J('t2'), np.load(os.path.join(RES, 't2_curves.npz'))
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
    r, c2 = z['r'], float(z['c2'])
    ref = 1/(4*np.pi*c2*r)
    ax[0].loglog(r, z['tally'], color=C[0], label='time-integral of the deficit\n(packet-carried U)')
    ax[0].loglog(r, z['current']/c2, color=C[1], label='link current / $c^2$ (sensed inflow)')
    ax[0].loglog(r, np.abs(z['level_deficit']) + 1e-18, color=C[7], label='|level deficit| (level-read)')
    ax[0].loglog(r, ref, color=PS.INK2, lw=1, ls='--', label='$S/4\\pi c^2 r$')
    ax[0].loglog(r, ref/r, color=PS.INK2, lw=1, ls=':', label='$S/4\\pi c^2 r^2$')
    ax[0].set_xlabel('distance from the sink (cells)')
    ax[0].set_ylabel('per unit sink strength')
    ax[0].set_title('What the flow layer offers a clock')
    ax[0].legend(fontsize=7)
    rows = d['rays']['rows']
    x = np.arange(len(rows))
    ax[1].bar(x - 0.2, [w['bend']/4 for w in rows], 0.4, color=C[0], label='bending / (4 a / b)')
    ax[1].bar(x + 0.2, [w['shapiro']/2 for w in rows], 0.4, color=C[1], label='Shapiro delay / (2 a ln ...)')
    ax[1].axhline(1, color=PS.INK2, lw=1, ls='--')
    ax[1].set_xticks(x, [f"b = {w['b']:.0f} a" for w in rows])
    ax[1].set_ylim(0.95, 1.05)
    ax[1].set_title(f"Packet-carried scalar: light  (redshift {d['radial']['ratio']:.5f},\nperihelion {d['rays']['perihelion'][0]:.4f}; level-read gives 0 for both bars)")
    ax[1].legend(fontsize=7)
    tr = d['tensor']['rows']
    x = np.arange(len(tr))
    ax[2].bar(x - 0.2, [w['tensor_share_scalar'] for w in tr], 0.4, color=C[7], label='one scalar species')
    ax[2].bar(x + 0.2, [w['tensor_share_ten'] for w in tr], 0.4, color=C[2], label='ten species')
    ax[2].set_yscale('log')
    ax[2].axhline(TH.T2_TENSOR_SCALAR_MAX, color=PS.INK2, lw=1, ls='--')
    ax[2].set_xticks(x, [str(tuple(w['probe'])) for w in tr], rotation=30, fontsize=7)
    ax[2].set_ylabel('plus + cross share of the far tidal field')
    ax[2].set_ylim(2e-6, 40)
    ax[2].set_title('Gravitational-wave polarisations at r = 60 cells')
    ax[2].legend(fontsize=7, loc='upper left', ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(PL, 'sm_t2_flow.png'))


def t5():
    d, z = J('t5'), np.load(os.path.join(RES, 't5_curves.npz'))
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.0))
    L = z['loads']
    ax[0].plot(L, z['hold'], 'o-', color=C[2], label='demand keeps running while stopped')
    ax[0].plot(L, z['doonly'], 's-', color=C[7], label='stopped shells draw nothing')
    ll = np.linspace(1, 8, 100)
    ax[0].plot(ll, 1 - (1 - 1/ll)**1.5, color=PS.INK2, lw=1, ls='--', label='$1-(1-1/\\mathrm{load})^{1.5}$')
    ax[0].set_xscale('log')
    ax[0].set_xlabel('load = bill per volume x $a^2$ / 2U*')
    ax[0].set_ylabel('far pull / content')
    ax[0].set_title('Stopped core (U* = 1.6): does gravity see the content?')
    ax[0].legend(fontsize=7)
    for i, load in enumerate((1.0, 2.0, 8.0)):
        ax[1].plot(np.arange(20) + 0.5, z[f'hold_{load}_duty'], color=C[i], label=f'hold, load {load:g}')
        ax[1].plot(np.arange(20) + 0.5, z[f'doonly_{load}_duty'], color=C[i], ls='--', label=f'draw nothing, load {load:g}')
    ax[1].set_xlabel('shell radius (cells)')
    ax[1].set_ylabel('fraction of ticks taken')
    ax[1].set_title("'hold': inflow = bill at every load while the inside does not tick")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(PL, 'sm_t5_core.png'))


def t1():
    d, z = J('t1'), np.load(os.path.join(RES, 't1_curves.npz'))
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.0))
    ax[0].plot(z['v'], z['sr'], color=PS.INK2, lw=1, ls='--', label='$\\sqrt{1-v^2}$')
    ax[0].plot(z['v'], z['additive'], color=C[7], label='additive tick budget, $1-v$')
    ax[0].plot(z['add_v'], z['add_rate'], 'x', color=C[7], label='timer automaton')
    nb = d['posthoc']['narrow']
    ax[0].plot([w['v'] for w in nb], [w['clock_ratio']*np.sqrt(1 - w['v']**2) for w in nb], 'o', color=C[0], label='walk packets (sigma 600, post hoc)')
    ax[0].plot(z['pk_v'], z['pk_clock'], 's', mfc='none', color=C[0], label='walk packets (sigma 80, registered)')
    ax[0].set_xlabel('speed v / c')
    ax[0].set_ylabel('internal clock rate')
    ax[0].set_title('Clock rate against speed')
    ax[0].legend(fontsize=7)
    ax[1].semilogx(z['scan_v'], z['scan_ratio'], 'o-', color=C[0], label='walk (exact dispersion, m = 0.05)')
    ax[1].axvline(10/2.99792458e8, color=PS.INK2, lw=1, ls=':')
    ax[1].text(10/2.99792458e8*1.3, 1.0002, '10 m/s', fontsize=8, color=PS.INK2)
    ax[1].axhline(1, color=PS.INK2, lw=1, ls='--')
    ax[1].set_ylim(0.999, 1.002)
    ax[1].set_xlabel('speed v / c')
    ax[1].set_ylabel('clock shift / ($v^2/2$)')
    ax[1].set_title(f"Low speed: smooth.  Additive budget would sit at 2/v\n({d['additive_10ms']['ratio']:.2e} at 10 m/s, off scale)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(PL, 'sm_t1_kinematics.png'))


def t3():
    d = J('t3')
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.0))
    b = d['battery'] + [d['battery_threshold_row']]
    b.sort(key=lambda w: w['B'])
    ax[0].semilogx([w['B'] for w in b], [w['rate_over_inflow'] for w in b], 'o-', color=C[0], label='steady inflow')
    ax[0].semilogx([w['B'] for w in d['noisy']], [w['rate_over_inflow'] for w in d['noisy']], 's-', color=C[1], label='noisy inflow')
    ax[0].semilogx([w['B'] for w in d['noisy']], [w['var_over_inflow_var'] for w in d['noisy']], '^--', color=C[1], label='noisy: tick-count variance / inflow variance')
    ax[0].axhline(1, color=PS.INK2, lw=1, ls='--')
    ax[0].set_xlabel('battery capacity (units; one tick costs 1)')
    ax[0].set_ylabel('ratio')
    ax[0].set_title('Battery size drops out above ~1 unit + one step of inflow')
    ax[0].legend(fontsize=7)
    names = ['JILA mm clock\n(upper bound)', 'Cs 70 s hold\n(upper bound)', 'random 0/1 funding,\nEarth surface (excluded)']
    vals = [d['D_jila'], d['D_cs'], d['D_random']]
    ax[1].bar(names, vals, color=[C[0], C[0], C[7]])
    ax[1].set_yscale('log')
    for i, v in enumerate(vals):
        ax[1].text(i, v*2, f"{v:.1e} s", ha='center', fontsize=8)
    ax[1].set_ylim(1e-56, 1e-28)
    ax[1].set_ylabel('tick-timing noise D (s)')
    ax[1].set_title(f"Bounds: D; cell < {d['cell_max_m']:.1e} m; supply > {d['supply_planck']:.1f}/Planck tick")
    fig.tight_layout()
    fig.savefig(os.path.join(PL, 'sm_t3_bounds.png'))


if __name__ == '__main__':
    for f in (t4, t2, t5, t1, t3):
        f()
        print('wrote', f.__name__)
