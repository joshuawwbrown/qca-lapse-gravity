# Part 2: does a frozen core's pull track its contents?  'afford' rule of round 3 (mode 2) against 'afford + debt' (mode 3).
# The pull on anything outside is set by the T drawn in through the boundary per sweep (2D Gauss law), so "tracking"
# means: inflow per sweep = c x packets held, whatever state the packets are in.
import numpy as np, glob, os
from scipy.fft import dstn, idstn
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O = '../checks4/out2/'
cols = "sweep packets refused maxnow maxever centre inflow burn active blkzero blksrc r_zero r_frozen r_half n_frozen reb5 maxreb exits exits_blk tmin debt ninneg".split()
def load(name):
    L = open(O + name + '.txt').read().splitlines(); h = L[0].split()
    par = dict(N=int(h[2]), T0=int(h[4]), D=float(h[6]), c=int(h[8]), kappa=float(h[12]), mode=int(h[18]))
    rows = [dict(zip(cols, map(float, l.split()))) for l in L[2:]]
    return par, rows
def escape_radius(par, pr):
    rr = pr[:, 0]; lnT = np.log(np.maximum(pr[:, 2], 0) + 1)
    def escapes(r0):
        r, v = r0, 1.0
        for _ in range(100000):
            g = np.interp(r + 0.5, rr, lnT) - np.interp(r - 0.5, rr, lnT); v = min(1.0, v - par['kappa']*g)
            if v <= 0: return False
            r += v
            if r >= rr[-1] - 1: return True
        return False
    r0s = np.arange(1, rr[-1] - 2, 0.25); ok = [escapes(r0) for r0 in r0s]
    return r0s[np.argmax(ok)] if any(ok) else np.nan
print("feed 1 packet/sweep for F sweeps, then left alone to sweep 40000 (T0 = 2000, D = 0.2, c = 1, kappa = 1, box radius 48)")
print("rule     F      held  ticking  inflow/sweep  inflow/(c x held)  matter radius  r(T<=0)  r(T<T0/2)  escape radius  left after feed stop   total debt")
res = {2: [], 3: []}
for F in (750, 1500, 3000, 4500, 9000, 18000):
    for mode in (2, 3):
        par, rows = load(f'm{mode}_F{F}'); L = rows[-1]; pr = np.loadtxt(O + f'm{mode}_F{F}_prof.txt')
        inflow = np.mean([r['inflow'] for r in rows[-3:]]); atstop = [r for r in rows if r['sweep'] >= F][0]
        # matter radius: radius containing 95% of the packets
        cum = np.cumsum(pr[:, 1]*pr[:, 3]); rm = pr[np.searchsorted(cum, 0.95*cum[-1]), 0]
        rh = escape_radius(par, pr)
        res[mode].append((L['packets'], inflow, L['r_zero'], rh, rm))
        print(f"{'afford' if mode == 2 else 'debt  '} {F:6d}  {L['packets']:6.0f}   {L['active']:.3f}   {inflow:9.1f}       {inflow/L['packets']:.3f}          {rm:5.1f}       {L['r_zero']:5.2f}    {L['r_half']:5.2f}      {rh:5.2f}        {L['exits'] - atstop['exits']:4.0f}             {L['debt']:.0f}")
for name in ('m3_F3000_seed2', 'm3_F3000_T4000'):
    par, rows = load(name); L = rows[-1]; pr = np.loadtxt(O + name + '_prof.txt'); inflow = np.mean([r['inflow'] for r in rows[-3:]])
    print(f"debt   {name[3:]:>14s}: held {L['packets']:.0f}, inflow/(c x held) {inflow/L['packets']:.3f}, r(T<=0) {L['r_zero']:.2f}, r(T<T0/2) {L['r_half']:.2f}, escape radius {escape_radius(par, pr):.2f}")
# 2D Laplace prediction for the debt rule: T(r) = T0 - (c N / 2 pi D) ln(Reff / r) outside the matter
r3 = np.array(res[3]); Reff = 48*1.08
print("\ndebt rule against the 2D Laplace profile T = T0 - (cN/2 pi D) ln(R/r)  (R = 1.08 x 48 for the square box):")
for Np, infl, rz, rh, rm in r3:
    pz = Reff*np.exp(-2*np.pi*0.2*2000/Np); ph = Reff*np.exp(-(1 - np.exp(-0.5))*2*np.pi*0.2*2000/Np)
    print(f"   {Np:6.0f} packets: r(T<=0) measured {rz:5.2f}, predicted {pz:5.2f};  escape radius measured {rh:5.2f}, predicted (T = e^-1/2 T0) {ph:5.2f}")
# time course of one debt run
par, rows = load('m3_F3000')
print("\ndebt rule, F = 3000: sweep / packets / inflow per sweep / total debt   (inflow relaxes to the bill on the diffusion time R^2/D ~ 1e4 sweeps)")
print("   " + "   ".join(f"{int(r['sweep'])}: {int(r['packets'])} / {r['inflow']:.0f} / {r['debt']:.0f}" for r in rows[1::3]))

# ---- 3D: steady signed level round a billed lump, cube with the reservoir on its faces (exact lattice solve by sine transform)
n = 95; D, T0 = 0.2, 2000.0; k = np.arange(1, n + 1); lam = 2*np.cos(np.pi*k/(n + 1)) - 2
LAM = lam[:, None, None] + lam[None, :, None] + lam[None, None, :]
c0 = n//2; ax = np.arange(n) - c0; X, Y, Z = np.meshgrid(ax, ax, ax, indexing='ij'); R = np.sqrt(X*X + Y*Y + Z*Z)
print("\n3D check (95^3 cells, reservoir on the faces, bill S spread over a ball of radius 3): radius where the level reaches zero / half")
print("     S (units/sweep)     r(T=0) measured   S/(4 pi D T0) corrected for the box    r(T=T0/2) measured   ratio to r(T=0)")
out3 = []
for S in (15000, 30000, 60000, 120000):
    s = np.where(R <= 3, 1.0, 0.0); s *= S/s.sum()
    T = T0 + idstn(dstn(s, type=1)/(D*LAM), type=1)
    prof = np.array([T[(R >= r - 0.5) & (R < r + 0.5)].mean() for r in range(1, c0)]); rr = np.arange(1, c0)
    rz = np.interp(0, prof, rr); rhalf = np.interp(T0/2, prof, rr)
    Rb = (c0 + 1)*1.1                                     # effective radius of the cube's boundary (fitted once, by eye, from the profile)
    pred = 1/(4*np.pi*D*T0/S + 1/Rb)
    out3.append((S, rz, pred)); print(f"     {S:8d}            {rz:6.2f}             {pred:6.2f}                          {rhalf:6.2f}            {rhalf/rz:.2f}")
print("   -> the zero-level (frozen) radius grows in proportion to the bill, i.e. to the mass, as a horizon should (until the box wall is felt)")

# ---- plots
fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
r2 = np.array(res[2])
axs[0].plot(r2[:, 0], r2[:, 1], 'o-', label="'afford' rule (round 3)"); axs[0].plot(r3[:, 0], r3[:, 1], 's-', label="'afford' + debt")
xx = np.array([0, r2[:, 0].max()]); axs[0].plot(xx, xx, 'k:', label='inflow = c x packets held')
axs[0].set_xlabel('packets held'); axs[0].set_ylabel('T drawn in through the boundary per sweep (= far pull)'); axs[0].legend(); axs[0].set_title('does the pull track the contents?')
for F, col in ((1500, 'C0'), (3000, 'C1'), (4500, 'C2')):
    for mode, ls in ((2, '--'), (3, '-')):
        pr = np.loadtxt(O + f'm{mode}_F{F}_prof.txt'); axs[1].plot(pr[:, 0], pr[:, 2]/2000, ls, color=col, label=f"{'afford' if mode == 2 else 'debt'}, fed {F}")
axs[1].axhline(0, color='k', lw=0.5); axs[1].set_ylim(-2.5, 1.05); axs[1].set_xlabel('radius (cells)'); axs[1].set_ylabel('time-mean T level / T0  (negative = debt)'); axs[1].legend(fontsize=7); axs[1].set_title('T level profile')
axs[2].plot(r3[:, 0], r3[:, 2], 's-', label='radius of the T <= 0 (frozen) region'); axs[2].plot(r3[:, 0], r3[:, 3], '^-', label='escape radius (horizon)'); axs[2].plot(r3[:, 0], r3[:, 4], 'o-', label='radius holding 95% of the packets')
nn = np.linspace(600, r3[:, 0].max(), 100); axs[2].plot(nn, Reff*np.exp(-2*np.pi*0.2*2000/nn), 'k:', label='2D Laplace prediction for T = 0')
axs[2].set_xlabel('packets held'); axs[2].set_ylabel('radius (cells)'); axs[2].legend(fontsize=7); axs[2].set_title('debt rule: frozen region and horizon grow with content')
plt.tight_layout(); plt.savefig('../checks4/p2_debt_rule.png', dpi=110)
print("\nplot: p2_debt_rule.png")
