"""Plots from results/tests.json and results/cost.json -> plots/*.png"""
import ast
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']   # fixed categorical order
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
plt.rcParams.update({'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 10, 'legend.frameon': False, 'lines.linewidth': 2})
PI = math.pi
T = json.load(open('results/tests.json'))
D = T['data']


def k2(d):
    """json turned tuple keys into repr strings"""
    return {ast.literal_eval(k) if k.startswith('(') else k: v for k, v in d.items()}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f'plots/{name}', dpi=130)
    plt.close(fig)
    print('wrote plots/' + name)


# ---------------------------------------------------------------- T1
fig, ax = plt.subplots(figsize=(6, 3.6))
x = 0
for i, Tk in enumerate(['0.5', '0.9']):
    d = D['t1'][Tk]
    cnt = k2(d['counts'])
    r = k2(d['ref'])
    n = sum(cnt.values())
    for j, o in enumerate([('T',), ('R',)]):
        f = cnt.get(o, 0) / n
        p = r[o]
        sig = math.sqrt(p * (1 - p) / n)
        ax.bar(x, f, width=0.7, color=C[j], label=('transmitted' if j == 0 else 'reflected') if i == 0 else None)
        ax.errorbar(x, f, yerr=4 * sig, color=INK, capsize=3, lw=1)
        ax.plot([x - 0.38, x + 0.38], [p, p], color=INK, lw=1.2, ls='--', label='reference |amp|^2' if (i, j) == (0, 0) else None)
        ax.text(x, f + 0.03, f'{f:.4f}', ha='center', color=INK, fontsize=8)
        x += 1
    x += 0.6
ax.set_xticks([0.5, 3.1])
ax.set_xticklabels(['50/50 splitter', '90/10 splitter'])
ax.set_ylabel('detector frequency (N=1e5 each)')
ax.set_ylim(0, 1.05)
ax.legend(loc='upper left')
ax.set_title('T1 beam splitter: engine samples (bars, 4 sigma) vs reference (dashes)', fontsize=9)
save(fig, 't1_beamsplitter.png')

# ---------------------------------------------------------------- T2 fringes with markers
fig, ax = plt.subplots(figsize=(7, 4))
phis = np.linspace(0, 2 * PI, 200)
mk = D['t2_marker']
for i, (ck, v) in enumerate(sorted(mk.items(), key=lambda kv: float(kv[0]))):
    c = float(ck)
    Vr = abs(math.cos(c))
    ax.plot(phis, (1 + Vr * np.cos(phis)) / 2, color=C[i], lw=1.5,
            label=f'marker overlap cos chi = {math.cos(c):.3f}')
    cu = np.array(v['curve'])
    ax.plot(cu[:, 0], cu[:, 1], 'o', color=C[i], ms=6, mec='white', mew=1.5)
fr = np.array(D['t2_fringe'])
ax.plot(fr[:, 0], fr[:, 2], 'x', color=INK, ms=6, label='no marker: engine samples (N=2e4/phase)')
ax.set_xlabel('phase phi in upper arm (rad)')
ax.set_ylabel('P(detector DE)')
ax.set_title('T2 Mach-Zehnder: lines = reference, dots = engine exact enumeration', fontsize=9)
ax.legend(fontsize=8, loc='lower left')
save(fig, 't2_mz_fringes_markers.png')

# ---------------------------------------------------------------- T2 visibility
ab = D['ablations']
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
ax = axs[0]
cs = sorted(float(k) for k in mk)
ov = [math.cos(c) for c in cs]
ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls='--', label='QM: V = overlap')
ax.plot(ov, [mk[k]['V_exact'] for k in sorted(mk, key=float)], 'o', color=C[0], ms=8, mec='white', label='engine exact')
ax.errorbar(ov, [mk[k]['V_samp'] for k in sorted(mk, key=float)], yerr=[4 * mk[k]['sV'] for k in sorted(mk, key=float)],
            fmt='s', color=C[1], ms=4, capsize=3, label='engine sampled (4 sigma)')
ax.plot([0.0], [ab['loose_marker_V']], 'D', color=C[4], ms=8, label='ablation: loose merge (full marker)')
ax.set_xlabel('marker overlap |<m0|m1>| = cos chi')
ax.set_ylabel('fringe visibility V')
ax.legend(fontsize=8)
ax.set_title('which-path marker', fontsize=9)
ax = axs[1]
dec = np.array(D['t2_decoh'])
ax.plot(dec[:, 0], dec[:, 2], color=INK2, lw=1, ls='--', label='cos^n(pi/6)')
ax.plot(dec[:, 0], dec[:, 1], 'o', color=C[0], ms=8, mec='white', label='engine exact')
ax.set_xlabel('number of weak environment packets passed')
ax.set_ylabel('V')
ax.set_title('decoherence by weak scattering', fontsize=9)
ax.legend(fontsize=8)
save(fig, 't2_visibility.png')

# ---------------------------------------------------------------- T2 eraser
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, nm, title in ((axs[0], 'diag-delayed', 'marker read in diagonal basis AFTER photon detected'),
                      (axs[1], 'Z-delayed', 'marker read in which-path (Z) basis')):
    e = D['t2_eraser'][nm]
    for i, m in enumerate(('m+', 'm-')):
        cu = np.array(e[m]['curve'])
        ax.plot(cu[:, 0], cu[:, 1], 'o-', color=C[i], ms=6, mec='white', lw=1.5, label=f'P(DE | marker {m})')
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('phase phi (rad)')
axs[0].set_ylabel('conditional P(DE), engine exact')
axs[0].legend(fontsize=8)
fig.suptitle('T2 quantum eraser (full marker): post-selection restores V=1 only in the diagonal basis', fontsize=9)
save(fig, 't2_eraser.png')

# ---------------------------------------------------------------- T3 CHSH
fig, ax = plt.subplots(figsize=(8, 4))
labels, vals, errs, cols = [], [], [], []
for tn, v in D['t3'].items():
    labels.append(tn.replace(' order', '\norder'))
    vals.append(v['S_samp'])
    errs.append(4 * v['sS'])
    cols.append(C[0])
for nm, key in (('no board\n(equal)', 'noboard_chsh_equal'), ('per-packet\nscalars', 'scalars_chsh_A-first'),
                ('loose\nmerge', 'loose_chsh'), ('same-tick\nignores board', 'stale_chsh_equal'),
                ('literal\nresolver', 'literal_chsh')):
    labels.append(nm)
    vals.append(ab[key])
    errs.append(0)
    cols.append(C[1])
xs = np.arange(len(vals))
ax.bar(xs, vals, color=cols, width=0.65)
ax.errorbar(xs[:4], vals[:4], yerr=errs[:4], fmt='none', color=INK, capsize=3, lw=1)
for x_, v in zip(xs, vals):
    ax.text(x_, v + 0.06, f'{v:.3f}', ha='center', fontsize=8, color=INK)
ax.axhline(2 * math.sqrt(2), color=INK, ls='--', lw=1)
ax.axhline(2, color=INK2, ls=':', lw=1)
ax.text(len(vals) - 0.5, 2 * math.sqrt(2) + 0.05, '2 sqrt 2', ha='right', fontsize=8, color=INK)
ax.text(len(vals) - 0.5, 2.05, 'local bound 2', ha='right', fontsize=8, color=INK2)
ax.set_xticks(xs)
ax.set_xticklabels(labels, fontsize=7)
ax.set_ylabel('CHSH S')
ax.set_ylim(0, 3.2)
ax.set_title('T3 CHSH: design (blue, sampled 4x1e5, 4 sigma) vs ablations (orange, exact)', fontsize=9)
save(fig, 't3_chsh.png')

# ---------------------------------------------------------------- T3b no-signalling
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
for ax, (bn, v) in zip(axs, D['t3_nosig'].items()):
    first = '+' if 'pol' in bn else 'B1'
    conds = list(v['sampled'].keys())
    fs, es = [], []
    for c in conds:
        t = v['sampled'][c]
        n = sum(t.values())
        f = t.get(first, 0) / n
        fs.append(f)
        es.append(4 * math.sqrt(f * (1 - f) / n))
    ex = v['exact'][conds[0]][first]
    ax.errorbar(range(len(conds)), fs, yerr=es, fmt='o', color=C[0], capsize=3, ms=5)
    ax.axhline(ex, color=INK, ls='--', lw=1)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c.replace(' ', '\n', 1) for c in conds], fontsize=6.5)
    ax.set_title(f'{bn if bn.startswith("Bob") else "Bob " + bn}: P({first})  chi2 p={v["p"]:.2f}', fontsize=8.5)
axs[0].set_ylabel("Bob's local frequency (1e5 pairs each, 4 sigma)")
fig.suptitle("T3b no-signalling: Bob's statistics vs Alice's setting, whether she measures, and timing", fontsize=9)
save(fig, 't3_nosignalling.png')

# ---------------------------------------------------------------- T4 GHZ
fig, ax = plt.subplots(figsize=(7, 3.4))
items = list(D['t4'].items())
xs = np.arange(len(items))
ax.bar(xs, [v['M_samp'] for _, v in items], color=C[0], width=0.6)
ax.errorbar(xs, [v['M_samp'] for _, v in items], yerr=[4 * v['sM'] for _, v in items], fmt='none', color=INK, capsize=3)
ax.bar([len(items)], [ab['scalars_ghz']], color=C[1], width=0.6)
ax.axhline(4, color=INK, ls='--', lw=1)
ax.axhline(2, color=INK2, ls=':', lw=1)
ax.set_xticks(list(xs) + [len(items)])
ax.set_xticklabels([v['order'] for _, v in items] + ['per-packet\nscalars'], fontsize=8)
ax.set_xlabel('order in which photons 1,2,3 resolve')
ax.set_ylabel('Mermin M')
ax.set_title('T4 GHZ: M = 4 in every resolution order (sampled 4x2e4, 4 sigma); local bound 2', fontsize=9)
save(fig, 't4_ghz.png')

# ---------------------------------------------------------------- T5 nested
fig, ax = plt.subplots(figsize=(7, 3.8))
names = [('DE',), ('DN',), ('Din',)]
pr = [(p, k2(d)) for p, d in D['t5']['proper']]
rf = [(p, k2(d)) for p, d in D['t5']['ref']]
li = [(p, k2(d)) for p, d in ab['literal_nested']]
for i, o in enumerate(names):
    ax.plot([p for p, _ in rf], [d.get(o, 0) for _, d in rf], color=C[i], lw=1.5, label=f'{o[0]} reference')
    ax.plot([p for p, _ in pr], [d.get(o, 0) for _, d in pr], 'o', color=C[i], ms=6, mec='white')
    ax.plot([p for p, _ in li], [d.get(o, 0) for _, d in li], 'x', color=C[i], ms=7)
ax.plot([], [], 'o', color=INK2, label='engine (dots)')
ax.plot([], [], 'x', color=INK2, label='literal-resolver ablation (x)')
ax.set_xlabel('outer phase phi (rad), inner theta = pi/2')
ax.set_ylabel('probability')
ax.legend(fontsize=8, ncol=2)
ax.set_title('T5 nested interferometer: projecting only what the detector measures is necessary', fontsize=9)
save(fig, 't5_nested.png')

# ---------------------------------------------------------------- T7 HOM
fig, ax = plt.subplots(figsize=(7, 3.4))
cfg = ['same pol, same tick', 'orthogonal pol', 'delayed 2 ticks']
w = 0.27
for j, (lab, suf, col) in enumerate((('reference (bosons)', None, INK2), ('distinguishable packets', 'packets', C[1]),
                                     ('bosonic extension', 'boson', C[0]))):
    vals = [D['t7'][f'{c}|packets']['coinc_ref'] if suf is None else D['t7'][f'{c}|{suf}']['coinc_exact'] for c in cfg]
    ax.bar(np.arange(3) + (j - 1) * w, vals, width=w - 0.03, color=col, label=lab)
    for x_, v in zip(np.arange(3) + (j - 1) * w, vals):
        ax.text(x_, v + 0.015, f'{v:.2f}', ha='center', fontsize=8)
ax.set_xticks(range(3))
ax.set_xticklabels(cfg)
ax.set_ylabel('P(one photon at each detector)')
ax.set_ylim(0, 0.65)
ax.legend(fontsize=8)
ax.set_title('T7 Hong-Ou-Mandel (exact): the specified design fails the dip; symmetrised labels fix it', fontsize=9)
save(fig, 't7_hom.png')

# ---------------------------------------------------------------- cost
try:
    Cc = json.load(open('results/cost.json'))
except FileNotFoundError:
    Cc = None
if Cc:
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axs[0]
    combos = [((False, False, False), 'single path', C[0], '-'), ((False, False, True), 'single path + factorise', C[0], ':'),
              ((True, False, False), 'two-path superposition', C[1], '-'), ((True, False, True), 'two-path + factorise', C[1], ':'),
              ((True, True, False), 'markers on both arms', C[2], '-'), ((True, True, True), 'both arms + factorise', C[2], ':')]
    for (sup, both, fac), lab, col, ls in combos:
        rs = sorted([r for r in Cc['C3'] if r['superposed'] == sup and r['both'] == both and r['factorise'] == fac],
                    key=lambda r: r['n'])
        ax.plot([r['n'] for r in rs], [r['peak_amps'] for r in rs], ls=ls, marker='o', ms=4, color=col, label=lab)
    ax.set_yscale('log')
    ax.set_xlabel('number of weak scatterings (chi = pi/8)')
    ax.set_ylabel('peak non-zero amplitudes in one question')
    ax.legend(fontsize=7)
    ax.set_title('C3 table size vs scattering count (factorising helps only the single path)', fontsize=8.5)
    ax = axs[1]
    for fac, col, lab in ((False, C[0], 'no factorisation'), (True, C[1], 'with factorisation')):
        rs = sorted([r for r in Cc['C4'] if r['factorise'] == fac], key=lambda r: r['n_env'])
        ax.plot([r['n_env'] for r in rs], [r['peak_amps'] for r in rs], marker='o', ms=5, color=col, label=lab)
    ax.set_yscale('log')
    ax.set_xlabel('shared environment packets in the MZ arms')
    ax.set_ylabel('peak non-zero amplitudes in one question')
    ax.legend(fontsize=8)
    ax.set_title('C4 40 photons through a shared, never-read environment\n(curves coincide: factorisation does not help)', fontsize=8.5)
    save(fig, 'c_scaling.png')

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axs[0]
    for i, r in enumerate(Cc['C2']):
        rate = '1 photon/tick' if r['env'] == 0 else '1 photon/3 ticks'
        lab = f"GC {'on' if r['gc'] else 'off'}, {r['env']} env markers, {rate}"
        ax.plot(r['ticks'], r['open_q'], color=C[i], lw=1.5, label=lab)
    ax.set_xlabel('tick')
    ax.set_ylabel('open questions')
    ax.legend(fontsize=7.5)
    ax.set_title('C2 steady source: GC off leaks one question per undetected photon', fontsize=9)
    ax = axs[1]
    for i, r in enumerate(Cc['C2']):
        ax.plot(r['ticks'], r['packets'], color=C[i], lw=1.2)
    r = [r for r in Cc['C2'] if r['gc'] and r['env'] == 0][0]
    ax.set_xlabel('tick')
    ax.set_ylabel('live copies = board polls per tick')
    ld, lo = np.mean(r['life_det']), np.mean(r['life_dormant'])
    ax.set_title(f'board polls per tick; lifetimes (GC on): detected {ld:.0f}, never-detected {lo:.0f} ticks', fontsize=8.5)
    save(fig, 'c_steady.png')
