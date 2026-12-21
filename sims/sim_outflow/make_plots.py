"""Plots for Plan K (reads results/*.json, *.npz; writes plots/outflow_*.png)."""
import json
import os

import numpy as np

import plotstyle as PS
from plotstyle import plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES, OUT = os.path.join(HERE, 'results'), os.path.join(HERE, 'plots')
PS.apply()
C = PS.SERIES
load = lambda n: json.load(open(os.path.join(RES, n + '.json')))


def k1():
    d = load('k1')
    rows = d['rows']
    names = []
    for r in rows:
        if r['variant'] not in names:
            names.append(r['variant'])
    masses = sorted({r['m'] for r in rows})
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, kom, ttl in ((axs[0], 0.0, 'Packet at rest'), (axs[1], max(r['k_over_m'] for r in rows), 'Packet moving towards the mass (v about 0.28)')):
        for i, m in enumerate(masses):
            xs = [next(r['a_wave'] for r in rows if r['variant'] == nm and r['m'] == m and r['k_over_m'] == kom) for nm in names]
            ax.plot(xs, np.arange(len(names)) + (i - 1)*0.18, 'o', color=C[i], label=f'm = {m}')
        ax.axvline(0, color=PS.AXIS, lw=1)
        ax.axvline(d['summary']['f0']**4, color=PS.INK2, lw=1, ls='--')
        ax.set_title(ttl)
        ax.set_xlabel('fall acceleration / g   (dashed: f0^4, the per-rotation rule at rest)')
    axs[0].set_yticks(np.arange(len(names)))
    axs[0].set_yticklabels(names)
    axs[0].invert_yaxis()
    axs[1].legend(loc='center right')
    fig.suptitle('K1  Free fall on the 1D walk: only a tilt in step with the packet\'s own phase rotation is mass-independent', x=0.01, ha='left', fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'outflow_k1_fall.png'))
    plt.close(fig)


def k2():
    d, z = load('k2'), np.load(os.path.join(RES, 'k2_curves.npz'))
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.loglog(z['r'], z['tally'], color=C[0], label='signed running total (carried U)')
    ax.loglog(z['r'], z['potential'], color=PS.INK, lw=1, ls='--', label='a / r (potential)')
    ax.loglog(z['r'], z['current_read'], color=C[1], label='current-read: local link outflow x cell / c^2')
    ax.set_xlabel('r / a')
    ax.set_ylabel('clock reading U')
    ax.set_title('K2  Only the running total is a clock; the local outflow is the force')
    ax.text(0.03, 0.05, f"redshift 5a to 50a: running total {d['signed']['ratio']:.5f} (GR 0.83527)\n"
            f"current-read shows {d['current_read']['redshift_shown']/d['current_read']['redshift_gr']:.3f} of it, slope {d['current_read']['exponent']:.2f}\n"
            f"rectified: round trip leaves U = +{d['rectified']['round_trip']:.3f};  no level term: parked clocks show 0",
            transform=ax.transAxes, fontsize=8, color=PS.INK2)
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'outflow_k2_clock.png'))
    plt.close(fig)


def k3():
    d = load('k3')
    names = list(d['rays'])
    bend = [d['rays'][n][1]['bend'] for n in names]
    shap = [d['rays'][n][1]['shapiro'] for n in names]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    y = np.arange(len(names))
    ax.barh(y - 0.19, bend, 0.36, color=C[0], label='bending x b / a  (GR 4)')
    ax.barh(y + 0.19, shap, 0.36, color=C[1], label='Shapiro factor  (GR 2)')
    for yy, b, s in zip(y, bend, shap):
        ax.text(b + 0.05, yy - 0.19, f'{b:.3f}', va='center', fontsize=8)
        ax.text(s + 0.05, yy + 0.19, f'{s:.3f}', va='center', fontsize=8)
    ax.axvline(4, color=C[0], lw=1, ls='--')
    ax.axvline(2, color=C[1], lw=1, ls='--')
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 4.8)
    ax.set_title(f"K3  Light at b = 1000 a: a steering tilt alone gives no delay  (perihelion {d['perihelion'][0]:.4f})")
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'outflow_k3_light.png'))
    plt.close(fig)


def k4():
    d = load('k4')
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, (world, lab) in enumerate((('A', 'rule A (coin m f, hop f^2)'), ('coin', 'coin m f, hop unslowed'))):
        rr = sorted([r for r in d['rows'] if r['world'] == world], key=lambda r: r['n'])
        axs[0].plot([r['n'] for r in rr], [r['R'] for r in rr], 'o-', color=C[i], label=lab)
        axs[0].plot([r['n'] for r in rr], [r['R_eik'] for r in rr], 'x', color=PS.INK2, ms=6)
        axs[1].plot([r['n'] for r in rr], [r['M_inertial']/r['E_b'] for r in rr], 'o-', color=C[i], label='inertia / energy, ' + lab)
        axs[1].plot([r['n'] for r in rr], [r['weight']/r['E_b'] for r in rr], 's--', color=C[i], label='weight / energy, ' + lab)
    for ax in axs:
        ax.axhline(1, color=PS.INK, lw=1, ls='--')
        ax.set_xticks([0, 1, 2])
        ax.set_xlabel('contact phase scaled by f^n')
    axs[0].set_ylabel('fall of the bound pair / fall of a free packet')
    axs[0].set_title('K4  No scaling makes the pair fall freely (x: eikonal)')
    axs[1].set_title('Why: the bond lowers the energy, not the inertia')
    axs[0].legend()
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'outflow_k4_composite.png'))
    plt.close(fig)


def k5():
    d = load('k5')['runs']
    rules = [('signed', 'signed + level'), ('rect', 'outflow only + level'), ('nolevel', 'signed, no level term')]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    y = np.arange(len(rules))
    for i, (label, run) in enumerate(d.items()):
        vals = [max(run['mismatch'][k], 1e-17) for k, _ in rules]
        ax.barh(y + (i - 0.5)*0.36, vals, 0.34, color=C[i], label=label)
        for yy, v, (k, _) in zip(y, vals, rules):
            ax.text(v*1.6, yy + (i - 0.5)*0.36, 'exactly 0' if run['mismatch'][k] == 0 else f"{run['mismatch'][k]:.2g}", va='center', fontsize=8)
    ax.set_xscale('log')
    ax.set_xlim(1e-17, 1e3)
    ax.set_yticks(y)
    ax.set_yticklabels([n for _, n in rules])
    ax.invert_yaxis()
    ax.set_xlabel('largest U mismatch between branches arriving in the same cell / U gained')
    ax.set_title('K5  Only the signed total with the level term is the same on every route')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'outflow_k5_branch.png'))
    plt.close(fig)


for fn in (k1, k2, k3, k4, k5):
    fn()
    print('wrote', fn.__name__)
