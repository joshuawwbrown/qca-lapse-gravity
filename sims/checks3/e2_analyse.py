# Experiment 2: tabulate the jam runs (e2_jam.c), fit scalings, plot.
import numpy as np, glob, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O = '../checks3/out/'
cols = "sweep packets refused maxnow maxever centre inflow burn active blkzero blksrc r_zero r_frozen r_half n_frozen reb5 maxreb exits exits_blk tmin".split()
def load(name):
    L = open(O + f'e2_{name}.txt').read().splitlines(); h = L[0].split()
    par = dict(N=int(h[2]), T0=int(h[4]), D=float(h[6]), c=int(h[8]), ch=int(h[10]), kappa=float(h[12]), feed=float(h[14]), sweeps=int(h[16]), mode=int(h[18]))
    rows = [dict(zip(cols, map(float, l.split()))) for l in L[2:]]
    return par, rows
names = sorted(os.path.basename(f)[3:-4] for f in glob.glob(O + 'e2_*.txt') if not f.endswith('_prof.txt') and 'analysis' not in f)
R = {n: load(n) for n in names}
mode_name = {0: 'literal', 1: 'fund', 2: 'afford'}
print("ALL RUNS (final state).  depth = packets in one cell; r_zero: area with time-mean T < 0.5; r_frozen: cells whose packets tick < 10% of the time;")
print("r_half: area with T < T0/2; ejected = packets that left the box (and, in brackets, those that had been refused a hop before)")
print(f"{'run':22s} {'rule':8s} {'T0':>5s} {'D':>5s} {'c':>2s} {'kappa':>5s} {'feed':>5s} | {'fed':>7s} {'held':>7s} {'maxdepth':>8s} {'/(D T0/c)':>9s} {'meandepth':>9s} {'/(D T0/c)':>9s} | {'r_zero':>6s} {'r_frz':>6s} {'r_half':>6s} | {'T burn/sweep':>12s} {'ticking':>7s} | ejected")
S = {}
for n in names:
    p, rows = R[n]; L = rows[-1]; fed = L['packets'] + L['exits']; sc = p['D']*p['T0']/p['c']
    md = L['n_frozen']/(np.pi*L['r_frozen']**2) if L['r_frozen'] > 0 else np.nan
    S[n] = dict(p, maxever=L['maxever'], meandepth=md, sc=sc, **{k: L[k] for k in ('r_zero', 'r_frozen', 'r_half', 'exits', 'exits_blk', 'packets', 'inflow')})
    print(f"{n:22s} {mode_name[p['mode']]:8s} {p['T0']:5d} {p['D']:5.2f} {p['c']:2d} {p['kappa']:5.2f} {p['feed']:5.2f} | {fed:7.0f} {L['packets']:7.0f} {L['maxever']:8.0f} {L['maxever']/sc:9.2f} {md:9.1f} {md/sc:9.2f} | {L['r_zero']:6.2f} {L['r_frozen']:6.2f} {L['r_half']:6.2f} | {L['burn']:12.1f} {L['active']:7.3f} | {L['exits']:.0f} ({L['exits_blk']:.0f})")
# ---- scaling of the maximum depth under the 'afford' rule
def fit(xs, ys): a = np.polyfit(np.log(xs), np.log(ys), 1); return a[0]
print("\nmaximum depth ever reached, 'afford' rule: power-law exponents from one-parameter scans (kappa = 0.05)")
T0s = [('T0_500', 500), ('T0_1000', 1000), ('mode2', 2000), ('T0_4000', 4000), ('T0_8000', 8000)]
print(f"   versus ambient level T0 {[int(S[n]['maxever']) for n, _ in T0s]}: exponent {fit([t for _, t in T0s], [S[n]['maxever'] for n, _ in T0s]):.2f}")
Ds = [('D_0.05', 0.05), ('D_0.1', 0.1), ('mode2', 0.2)]
print(f"   versus sharing rate D   {[int(S[n]['maxever']) for n, _ in Ds]}: exponent {fit([d for _, d in Ds], [S[n]['maxever'] for n, _ in Ds]):.2f}")
cs = [('mode2', 1), ('c_2', 2), ('c_4', 4)]
print(f"   versus cost per packet  {[int(S[n]['maxever']) for n, _ in cs]}: exponent {fit([c for _, c in cs], [S[n]['maxever'] for n, _ in cs]):.2f}")
fs = [('feed_0.25', 0.25), ('mode2', 1), ('feed_4', 4)]
print(f"   versus feed rate        {[int(S[n]['maxever']) for n, _ in fs]}: exponent {fit([c for _, c in fs], [S[n]['maxever'] for n, _ in fs]):.2f}")
seeds = [n for n in names if n.startswith('mode2')]
print(f"   six seeds at the base point: {[int(S[n]['maxever']) for n in seeds]}")
aff = [n for n in names if S[n]['mode'] == 2]
r = np.array([S[n]['maxever']/S[n]['sc'] for n in aff]); print(f"   all {len(aff)} 'afford' runs: max depth / (D T0 / c) = {r.mean():.2f} +- {r.std():.2f} (range {r.min():.2f}..{r.max():.2f})")
lit = [n for n in names if S[n]['mode'] != 2]
print("   'literal' and 'fund' rules: max depth grows with the amount fed, no ceiling: " + ", ".join(f"{n}: {int(S[n]['maxever'])} of {int(S[n]['packets'])} held (r_zero {S[n]['r_zero']:.1f})" for n in lit))
p, rows = R['mode0']; print("      mode0 max depth vs packets fed: " + ", ".join(f"{int(r_['packets'])}:{int(r_['maxnow'])}" for r_ in rows[3::4]))
# ---- two outcomes at weak nudge
print("\noutcomes with the 'afford' rule:")
for n in aff:
    s = S[n]; fed = s['packets'] + s['exits']; kind = 'extended frozen core' if s['r_frozen'] > 3 else 'compact clump (a few deep cells)'
    print(f"   {n:22s} kappa {s['kappa']:.2f} T0 {s['T0']:5d}: {kind:36s} ejected {s['exits']/fed*100:5.1f}% of feed; of those previously refused at the edge: {int(s['exits_blk'])}")
# ---- after the feed stops
for n in ('stopfeed', 'stopfeed_seed3', 'kappa1_stopfeed', 'stopfeed_mode0'):
    if n in R:
        p, rows = R[n]; a = [r_ for r_ in rows if r_['sweep'] == 20000][0]; b = rows[-1]
        print(f"   {n}: at feed stop (sweep 20000) held {a['packets']:.0f}, ejected so far {a['exits']:.0f}, r_frozen {a['r_frozen']:.2f}; 60000 sweeps later held {b['packets']:.0f}, ejected {b['exits']:.0f}, r_frozen {b['r_frozen']:.2f}, r_zero {b['r_zero']:.2f}, T burn {b['burn']:.0f}/sweep")
# ---- sink strength (total T burn = far pull) against content
print("\nsink strength of the jammed object (T burned per sweep = T drawn from the reservoir) against the number of packets it holds:")
for n in ('mode2', 'kappa1_seed1', 'kappa1_T0_8000'):
    p, rows = R[n]; print(f"   {n}: " + ", ".join(f"{int(r_['packets'])} -> {r_['burn']:.0f}" for r_ in rows[4::5]))
# ---- T profile outside the core: 2D Laplace solution T = A ln(r/r_a)?
print("\nT profile outside the core against the 2D Laplace form A ln(r / r_a):")
for n in ('mode2', 'kappa1_seed1', 'N145', 'D_0.05', 'kappa1_T0_8000'):
    p, rows = R[n]; pr = np.loadtxt(O + f'e2_{n}_prof.txt'); s = S[n]
    rmax = 0.8*(p['N'] - 1)/2; m = (pr[:, 0] >= s['r_frozen'] + 3) & (pr[:, 0] <= rmax)
    A, B = np.polyfit(np.log(pr[m, 0]), pr[m, 2], 1); ra = np.exp(-B/A); res = np.sqrt(np.mean((pr[m, 2] - A*np.log(pr[m, 0]) - B)**2))/p['T0']
    print(f"   {n:16s} box radius {(p['N']-1)//2}: r_a = {ra:5.2f} (r_zero {s['r_zero']:.2f}, r_frozen {s['r_frozen']:.2f}); rms misfit {res*100:.2f}% of T0; T = T0/2 at r = {ra*np.exp(p['T0']/(2*A)):.1f} by the fit, {s['r_half']:.1f} measured; r_half/r_frozen = {s['r_half']/s['r_frozen']:.2f}")
# ---- where is the horizon?  Launch a test packet radially outward at the top speed (1 cell/update) in the measured
#      time-mean T profile, with rule 3 (dv = -kappa d ln(T+1)/dr per update); find the smallest start radius that reaches the box edge.
print("\nescape test in the measured T profile (rule 3, top speed 1 cell per update):")
for n in ('kappa1_seed1', 'kappa1_T0_8000', 'kappa0.5', 'mode2'):
    p, rows = R[n]; pr = np.loadtxt(O + f'e2_{n}_prof.txt'); s = S[n]; lnT = np.log(pr[:, 2] + 1); rr = pr[:, 0]
    def escapes(r0):
        r, v = r0, 1.0
        for _ in range(100000):
            g = (np.interp(r + 0.5, rr, lnT) - np.interp(r - 0.5, rr, lnT)); v = min(1.0, v - p['kappa']*g)
            if v <= 0: return False
            r += v
            if r >= rr[-1] - 1: return True
        return False
    r0s = np.arange(1, rr[-1] - 2, 0.25); ok = [escapes(r0) for r0 in r0s]
    rh = r0s[np.argmax(ok)] if any(ok) else np.nan
    Th = np.interp(rh, rr, pr[:, 2])/p['T0']
    print(f"   {n:16s} kappa {p['kappa']:.2f}: escapes only from r >= {rh:.2f} cells (T there = {Th:.3f} T0; energy argument gives exp(-1/(2 kappa)) = {np.exp(-0.5/p['kappa']):.3f} of the edge level {pr[-1,2]/p['T0']:.3f} T0);  r_zero {s['r_zero']:.2f}, r_frozen {s['r_frozen']:.2f}, box edge {rr[-1]:.0f}")
# ---- plots
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for n, lab in (('mode2', "'afford' rule, kappa 0.05"), ('kappa1_seed1', "'afford' rule, kappa 1"), ('mode0', "literal rule"), ('mode2_seed2', "'afford', kappa 0.05, ejecting outcome")):
    p, rows = R[n]; pr = np.loadtxt(O + f'e2_{n}_prof.txt')
    ax[0].plot(pr[:, 0], pr[:, 2]/p['T0'], label=lab); ax[1].semilogy(pr[:, 0], pr[:, 3] + 1e-3, label=lab)
    a_ = pr[:, 5].copy(); a_[a_ < 0] = np.nan; ax[2].semilogy(pr[:, 0], a_ + 1e-6, label=lab)
ax[0].set_xlabel('radius (cells)'); ax[0].set_ylabel('time-mean T / T0'); ax[0].set_title('T level'); ax[0].legend(fontsize=7)
ax[1].set_xlabel('radius (cells)'); ax[1].set_ylabel('mean inbox depth (packets per cell)'); ax[1].set_title('packet density')
ax[2].set_xlabel('radius (cells)'); ax[2].set_ylabel('fraction of updates on which a packet ticks'); ax[2].set_title('local clock rate of matter')
plt.tight_layout(); plt.savefig('../checks3/e2_core_profiles.png', dpi=110); plt.close()
fig, ax = plt.subplots(2, 3, figsize=(13, 8))
for j, (n, lab) in enumerate((('mode2', "'afford' rule: frozen core"), ('mode0', "literal rule: runaway into a few cells"), ('mode2_seed2', "'afford', other outcome: clump + ejection"))):
    p, rows = R[n]; a = np.fromfile(O + f'e2_{n}_map.bin').reshape(p['N'], p['N'], 2)
    im = ax[0, j].imshow(np.log10(a[:, :, 1] + 1), cmap='magma'); ax[0, j].set_title(lab + '\nlog10(depth + 1)', fontsize=9); plt.colorbar(im, ax=ax[0, j])
    im = ax[1, j].imshow(a[:, :, 0]/p['T0'], cmap='viridis', vmin=0, vmax=1); ax[1, j].set_title('time-mean T / T0', fontsize=9); plt.colorbar(im, ax=ax[1, j])
plt.tight_layout(); plt.savefig('../checks3/e2_maps.png', dpi=100); plt.close()
fig, ax = plt.subplots(figsize=(5.5, 4.2))
for n in aff: ax.loglog(S[n]['sc'], S[n]['maxever'], 'o', color='C0' if S[n]['kappa'] < 0.3 else 'C1')
x = np.array([20, 2000]); ax.loglog(x, 0.8*x, 'k:', label='0.8 D T0 / c'); ax.set_xlabel('D T0 / c  (sharing rate x ambient level / cost per packet)'); ax.set_ylabel('largest inbox depth reached'); ax.legend(); ax.set_title("'afford' rule: depth ceiling (orange: kappa >= 0.5)", fontsize=9)
plt.tight_layout(); plt.savefig('../checks3/e2_depth_scaling.png', dpi=110); plt.close()
print("\nplots: e2_core_profiles.png, e2_maps.png, e2_depth_scaling.png")
