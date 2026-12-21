"""Plots for Plan F (edge round 2).  Reads results/*.json and *.npz only; writes plots/*.png."""
import json, math, os
import numpy as np
import plotstyle as PS
import matplotlib.pyplot as plt

PS.apply()
plt.rcParams['axes.axisbelow'] = True
HERE = os.path.dirname(os.path.abspath(__file__)); R = lambda f: os.path.join(HERE, 'results', f); P = lambda f: os.path.join(HERE, 'plots', f)
C = PS.SERIES
J = lambda f: json.load(open(R(f)))


def item_a():
    ch = J('itemA_chain.json'); d3 = J('itemA_3d.json')
    z = np.load(R('itemA_chain_curves.npz'), allow_pickle=True); cur = {str(n): z[f'c{i}'] for i, n in enumerate(z['names'])}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for (key, lab), c in zip((('relax | fast', '(a) current relaxes to the tally'), ('shared+copied | fast', 'no relaxation: shared current, copied tally'),
                              ('copy all | fast', 'no relaxation: copy everything'), ('diffuse | fast', '(c) diffusive smoothing')), C):
        h = cur[key]; ax[0].plot(h[:, 1], h[:, 6], color=c, label=lab, lw=1.6)
    ax[0].axhline(1, color=PS.INK2, lw=0.8, ls='--'); ax[0].set_xlabel('growth factor a'); ax[0].set_ylabel('pull read from the tally / true pull (r = 80 cells)')
    ax[0].set_title('Radial chain, discrete births: field of a bound body'); ax[0].legend(loc='upper left')
    for (rule, lab), c in zip((('relax', '(a) relaxation'), ('diffuse', '(c) diffusion')), (C[0], C[3])):
        t = ch['relaxation'][rule]['times']; r = [int(k) for k in t]; v = list(t.values())
        ax[1].loglog(r, v, 'o-', color=c, label=f"{lab}: time ~ r^{ch['relaxation'][rule]['exponent']:.2f}")
    ax[1].set_xlabel('radius r (cells)'); ax[1].set_ylabel('ticks to repair half of a wrong tally'); ax[1].set_title('Repair time against distance (static chain)'); ax[1].legend()
    names = list(d3['runs'].keys()); labs = ['(a), 100 ticks/level', '(a), 400 ticks/level', 'no relaxation']
    x = np.arange(2); wd = 0.26
    for i, (n, lab) in enumerate(zip(names, labs)):
        v = [d3['runs'][n]['12']['G_tally'], d3['runs'][n]['15']['G_tally']]
        b = ax[2].bar(x + (i - 1)*wd, v, wd*0.92, color=C[i], label=lab)
        for xx, vv in zip(x + (i - 1)*wd, v):
            ax[2].text(xx, vv + 0.05, f'{vv:.3f}', ha='center', fontsize=8, color=PS.INK)
    ax[2].axhline(1, color=PS.INK2, lw=0.8, ls='--'); ax[2].set_xticks(x); ax[2].set_xticklabels(['level 12 (a = 2)', 'level 15 (a = 4)'])
    ax[2].set_ylabel('tally read / static solution, 12-20 hops out'); ax[2].set_title('3D bisection mesh, levels 9 to 15'); ax[2].legend(loc='upper left')
    fig.tight_layout(); fig.savefig(P('itemA_inheritance.png')); plt.close(fig)


def item_d():
    d = J('itemD.json'); z = np.load(R('itemD_map.npz'))
    lR, lL = z['lR'], z['lL']
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    with np.errstate(all='ignore'):
        v_own = 1 - np.nanmin(z['loss_own'], axis=1); v_no = 1 - np.nanmin(z['loss_noown'], axis=1)
    ok = np.isfinite(v_own)
    ax[0].semilogy(10**lR[ok], np.maximum(v_own[ok], 1e-12), 'o-', color=C[0], ms=3, label='mass feels its own record')
    ax[0].semilogy(10**lR[ok], np.maximum(v_no[ok], 1e-12), 's-', color=C[1], ms=3, label='own record left out')
    ax[0].axhline(1 - 0.03, color=PS.INK2, lw=0.8, ls='--'); ax[0].text(10**lR[ok][0], 0.12, "dashed: critic's estimate (visibility above 0.97)", fontsize=8, color=PS.INK2)
    ax[0].set_xscale('log'); ax[0].set_ylim(1e-12, 2); ax[0].set_xlabel('blur length R0 (m)'); ax[0].set_ylabel('largest visibility left after 2.5 s (floored at 1e-12)')
    ax[0].set_title('One mass of the proposal: best case inside the surviving window'); ax[0].legend(loc='center left')
    row = d['table'][-1]; lam = 10.0**lL; gb, gn = row['backaction_per_lambda'], row['noise_times_lambda']
    ax[1].loglog(lam, gb*lam, color=C[0], label='burn back-action (rises with lambda)')
    ax[1].loglog(lam, gn/lam, color=C[1], label='gravity noise of the vacuum-floor record (falls with lambda)')
    ax[1].loglog(lam, gb*lam + gn/lam, color=PS.INK, lw=1.4, label='total')
    ax[1].axvspan(row['lam_lo'], row['lam_hi'], color=PS.GRID, alpha=0.6, lw=0); ax[1].axhline(0.44/2.5, color=PS.INK2, lw=0.8, ls='--')
    ax[1].text(row['lam_lo']*2, 0.44/2.5*1.3, 'entangling phase rate of the proposal', fontsize=8, color=PS.INK2)
    ax[1].set_ylim(1e-2, 1e6); ax[1].set_xlim(1e-33, 1e-12); ax[1].set_xlabel('burn strength lambda (1/s); shaded: surviving window'); ax[1].set_ylabel('loss rate of the superposition (1/s)')
    ax[1].set_title(f"Why it cannot be tuned away (R0 = {row['R0']:.1e} m)"); ax[1].legend(loc='upper center')
    fig.tight_layout(); fig.savefig(P('itemD_visibility.png')); plt.close(fig)


def item_c():
    d = J('itemC.json'); z = np.load(R('itemC_curves.npz')); c3 = np.load(R('itemC_c3.npz'))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for (k, lab), c in zip((('schw', 'Schwarzschild, gravitational l = 2'), ('modelA', 'model, metric wave operator'), ('modelB', 'model, transport form')), C):
        ax[0].semilogy(z['t'], np.abs(z[k]) + 1e-16, color=c, label=lab, lw=1.3)
    ax[0].set_xlim(0, 200); ax[0].set_ylim(1e-9, 2); ax[0].set_xlabel('time (GM/c^3)'); ax[0].set_ylabel('|wave| at r* = 20'); ax[0].set_title('Ringdown of an l = 2 pulse'); ax[0].legend()
    for (k, lab), c in zip((('shadow', 'shadow size'), ('freq', 'ring frequency'), ('dtau', 'damping time')), C):
        ax[1].plot(c3['c3'], 100*c3[k], color=c, label=lab)
    ax[1].axhspan(-26, 10, color=C[0], alpha=0.10, lw=0); ax[1].axhspan(0, 4, color=C[1], alpha=0.25, lw=0); ax[1].axhspan(-10, 9, color=C[2], alpha=0.12, lw=0)
    ax[1].axvline(0, color=PS.INK2, lw=0.8, ls='--'); ax[1].set_xlim(-0.3, 0.2); ax[1].set_ylim(-30, 30)
    ax[1].set_xlabel('c3 in f = exp(-U + c3 U^3)   (dashed: the model as it stands)'); ax[1].set_ylabel('deviation from Schwarzschild (%)')
    ax[1].set_title('One knob c3 against the data bands')
    ax[1].text(-0.29, 26, 'bands: EHT 2 sigma (blue), GW250114 frequency 90% (orange), damping time 90% (green)', fontsize=7.5, color=PS.INK2); ax[1].legend(loc='lower left')
    fig.tight_layout(); fig.savefig(P('itemC_strong_field.png')); plt.close(fig)


def item_b():
    d = J('itemB.json')
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    dirs = list(next(iter(d['scalar'].values()))['beta'].keys()); x = np.arange(len(dirs))
    for i, (k, v) in enumerate(d['scalar'].items()):
        ax[0].plot(x, [v['beta'][q] for q in dirs], 'o-' if k.startswith('vertex') else 's--', color=C[i//2], label=k, ms=5, lw=1.2)
    ax[0].set_xticks(x); ax[0].set_xticklabels(dirs); ax[0].set_xlabel('direction in the crystal'); ax[0].set_ylabel('beta in  omega^2 = c^2 k^2 [1 - beta (c k tick)^2]')
    ax[0].set_title('Light: k^2 term isotropic; the next term is not'); ax[0].legend(ncol=2, fontsize=7)
    L = ['3', '4', '5']; x = np.arange(3); wd = 0.26
    ser = (('along the motion', [d['link'][l]['T_xxxx'] for l in L]), ('across the motion', [d['link'][l]['T_xxyy'] for l in L]), ('scalar rule, same mesh', [d['link'][l]['scalar_c2'] for l in L]))
    for i, (lab, v) in enumerate(ser):
        ax[1].bar(x + (i - 1)*wd, v, wd*0.92, color=C[i], label=lab)
        for xx, vv in zip(x + (i - 1)*wd, v):
            ax[1].text(xx, vv*1.08, f'{vv:.3f}', ha='center', fontsize=8, color=PS.INK)
    ax[1].set_yscale('log'); ax[1].set_ylim(0.02, 3); ax[1].set_xticks(x); ax[1].set_xticklabels([f'level {l}' for l in L]); ax[1].set_ylabel('speed^2 (box units per tick)^2')
    ax[1].set_title('Link tally, one number per link, unit weights: two speeds'); ax[1].legend()
    fig.tight_layout(); fig.savefig(P('itemB_dispersion.png')); plt.close(fig)


def item_e():
    d = J('itemE.json')
    names = {'checkin': 'baseline', 'post': '(i) at posting', 'entry': '(ii) on entry'}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    phis = [0, 60, 90, 120, 180]
    for (r, lab), c, m in zip(names.items(), C, ('o-', 'x--', 's-')):
        ax[0].plot(phis, d['interferometer'][r]['P_DE'], m, color=c, label=lab, ms=7)
    ax[0].set_xlabel('phase in the other arm (degrees)'); ax[0].set_ylabel('P(detector DE)'); ax[0].set_title('Arm held 4 ticks in a core, then released'); ax[0].legend()
    x = np.arange(3); v = [d['bell'][r]['chsh_released'] for r in names]
    ax[1].bar(x, v, 0.5, color=[C[0], C[1], C[2]])
    for xx, vv in zip(x, v):
        ax[1].text(xx, vv + 0.04, f'{vv:.3f}', ha='center', fontsize=9, color=PS.INK)
    ax[1].axhline(2, color=PS.INK2, lw=0.8, ls='--'); ax[1].text(2.3, 2.03, 'classical limit', ha='right', fontsize=8, color=PS.INK2)
    ax[1].set_xticks(x); ax[1].set_xticklabels(list(names.values())); ax[1].set_ylabel('CHSH value after release'); ax[1].set_title("Bell pair, Alice's photon held then released")
    wd = 0.38
    e = [d['stream'][r]['entries'] for r in names]; q = [d['stream'][r]['open_questions'] for r in names]
    ax[2].bar(x - wd/2, e, wd*0.92, color=C[0], label='entries left on the board'); ax[2].bar(x + wd/2, q, wd*0.92, color=C[1], label='questions with more than one amplitude')
    for xx, vv in list(zip(x - wd/2, e)) + list(zip(x + wd/2, q)):
        ax[2].text(xx, vv + 0.15, str(vv), ha='center', fontsize=9, color=PS.INK)
    ax[2].set_xticks(x); ax[2].set_xticklabels(list(names.values())); ax[2].set_ylabel('count after 6 swallowed photons'); ax[2].set_title('What a core leaves behind'); ax[2].legend()
    fig.tight_layout(); fig.savefig(P('itemE_frozen_core.png')); plt.close(fig)


if __name__ == '__main__':
    for f in (item_a, item_d, item_c, item_b, item_e):
        f(); print('wrote', f.__name__)
