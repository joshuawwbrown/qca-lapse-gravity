# Experiment 1: read the time-domain runs (e1_tlayer.c), compare with the Fourier steady state (e1_steady_fft.py), make plots.
import numpy as np, json, glob, os, re
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
c = 0.5; ref = 1/(2*np.pi*20)            # static current pull of a unit sink at 20 cells
O = '../checks3/out/'
def read(fn):
    rows = []
    for ln in open(fn):
        tk = ln.split(); r = {}; d = None; i = 0
        while i < len(tk):
            k, v = tk[i], float(tk[i+1]); i += 2
            if k == 'd': d = int(v); continue
            r[k if d is None else f'{k}{d}'] = v
        rows.append(r)
    return rows
def extrap(rows, key):                    # value at the last time, and a + b/t extrapolation from the last two times
    a, b = rows[-2], rows[-1]; t1, t2 = a['t'], b['t']
    return b[key], (b[key]*t2 - a[key]*t1)/(t2 - t1)
fft = {(r['model'], r['v'], r['par']): r for r in json.load(open(O + 'e1_fft.json'))}
def line(tag, fn, model, v, par):
    rows = read(fn); L = rows[-1]; H = rows[len(rows)//2 - 1]
    out = []
    for key in ('Cahead20', 'Cbehind20', 'Cabeam_x20', 'Cabeam_y20', 'Fself_cur', 'Lahead20', 'Lbehind20', 'Labeam_x20', 'Labeam_y20', 'Fself_level'):
        out.append(extrap(rows, key))
    return rows, out
print("TIME-DOMAIN RUNS (4800 steps; sink of width 3 cells, 1 unit/step; pulls at 20 cells, in units of 1/(2 pi 20))")
print("'raw' = value at the last step, 'ext' = a + b/t extrapolation to infinite time, 'fft' = exact steady state")
print(" run                      | current reading: asym(raw)  asym(ext)  asym(fft) | lag deg raw / ext / fft  | Fself raw / ext / fft        | level reading Fself raw / fft | dE/dt*t")
def report(tag, fn, model, v, par):
    rows, o = line(tag, fn, model, v, par)
    asym = lambda a, b: (b + a)/(b - a)      # a = g_x ahead (negative), b = g_x behind
    lag = lambda x, y: np.degrees(np.arctan2(-x, -y))
    f = fft.get((model, v, par))
    fa = asym(f['C20'][0], f['C20'][1]) if f else np.nan; fl = lag(f['C20'][2], f['C20'][3]) if f else np.nan
    ff = f['Fself_cur']/ref if f else np.nan; ffl = f['Fself_level']/ref if f else np.nan
    E = [r['E'] for r in rows]; t = [r['t'] for r in rows]
    dEdt_t = (E[-1] - E[-2])/(t[-1] - t[-2])*0.5*(t[-1] + t[-2])
    print(f" {tag:24s} |        {asym(o[0][0], o[1][0]):+9.4f}  {asym(o[0][1], o[1][1]):+9.4f}  {fa:+9.4f} | {lag(o[2][0], o[3][0]):+6.2f} / {lag(o[2][1], o[3][1]):+6.2f} / {fl:+6.2f} | {o[4][0]/ref:+8.4f} / {o[4][1]/ref:+8.4f} / {ff:+8.4f} | {o[9][0]/ref:+8.4f} / {ffl:+8.4f} | {dEdt_t:8.4f}")
    return rows, o
res = {}
for v in (0, 0.05, 0.15, 0.3):
    fn = O + f'wave_g0_v{v}.txt'
    if os.path.exists(fn): res[('wave', v, 0.0)] = report(f'wave gam=0 v={v/c:.1f}c', fn, 'wave', v, 0.0)
for g in (0.001, 0.003, 0.01, 0.03, 0.1, 1.25):
    fn = O + f'wave_g{g}_v0.15.txt'
    if os.path.exists(fn): res[('wave', 0.15, g)] = report(f'wave gam={g} v=0.3c', fn, 'wave', 0.15, g)
for v in (0, 0.05, 0.3):
    fn = O + f'wave_g0.01_v{v}.txt'
    if os.path.exists(fn): res[('wave', v, 0.01)] = report(f'wave gam=0.01 v={v/c:.1f}c', fn, 'wave', v, 0.01)
for v in (0, 0.05, 0.15, 0.3):
    fn = O + f'diff_D0.2_v{v}.txt'
    if os.path.exists(fn): res[('diff', v, 0.2)] = report(f'diffusion D=0.2 v={v/c:.1f}c', fn, 'diff', v, 0.2)
# time history for gam = 0, to show the approach to zero as 1/t
print("\nundamped wave layer, current reading: self-force * t and (ahead+behind asymmetry) * t  (constant = pure 1/t transient, zero steady value)")
print("   predicted 2D tail of the switch-on:  Fself * t = -c v /(2 pi (c^2 - v^2)^1.5)")
for v in (0.05, 0.15, 0.3):
    k = ('wave', v, 0.0)
    if k in res:
        rows = res[k][0]
        print(f"   v = {v/c:.1f}c: Fself*t = " + " ".join(f"{r['Fself_cur']*r['t']:+.4f}" for r in rows) + f"   predicted {-c*v/(2*np.pi*(c*c - v*v)**1.5):+.4f}")
        print(f"            field energy E = " + " ".join(f"{r['E']:.4f}" for r in rows) + "   (grows like log t: the 2D near field being built, not a steady loss)")
        print(f"            energy flux through a box of half-size 60 around the sink, * t = " + " ".join(f"{r['boxflux']*r['t']:+.4f}" for r in rows[:-1]) + "   (last sample dropped: the wall echo of the switch-on reaches the box at t = 4800)")
fn = O + 'wave_g0_osc.txt'
if os.path.exists(fn):
    rows = read(fn); E = np.array([r['E'] for r in rows]); t = np.array([r['t'] for r in rows])
    print(f"positive control, sink shaken (amplitude 10 cells, peak speed 0.6c): E = " + " ".join(f"{e:.3f}" for e in E[1::2]))
    print(f"            dE/dt over the second half = {(E[-1]-E[len(E)//2-1])/(t[-1]-t[len(E)//2-1]):.3e} per step (steady radiation);  box flux averaged = {np.mean([r['boxflux'] for r in rows[len(rows)//2:]]):.3e}")
    k = ('wave', 0.3, 0.0)
    if k in res:
        r2 = res[k][0]; print(f"            same for the uniformly moving sink at 0.6c over its last interval: {(r2[-1]['E']-r2[-2]['E'])/(r2[-1]['t']-r2[-2]['t']):.3e} per step and falling as 1/t")
# lag versus distance and damping (steady state)
print("\nsteady-state lag angle (deg) of the current pull abeam of the sink, v = 0.3c:   gamma    d=20    d=40    d=80    | drag/static pull at 20")
lagf = lambda r, d: np.degrees(np.arctan2(-r[f'C{d}'][2], -r[f'C{d}'][3]))
prev = None
for g in (1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03):
    r = fft[('wave', 0.15, g)]; F = -r['Fself_cur']/ref
    print(f"                                                                          {g:7.4f}  {lagf(r,20):6.2f}  {lagf(r,40):6.2f}  {lagf(r,80):6.2f}   | {F:.4f}" + (f"   local exponent d ln(drag)/d ln(gamma) = {np.log(F/prev[1])/np.log(g/prev[0]):.2f}" if prev else ""))
    prev = (g, F)
print("   (box of the Fourier solve is 8192 cells; for gamma < 0.001 the wake is longer than the box, so those drags are lower bounds)")
# level reading, gam = 0: thrust
print("\nundamped wave layer, LEVEL reading (rule 3 as written): pull on a test body 20 cells ahead / behind (toward the sink = +), self-force (+ = forward)")
for v in (0, 0.05, 0.15, 0.3):
    k = ('wave', v, 0.0)
    if k in res:
        L = res[k][0][-1]
        print(f"   v = {v/c:.1f}c: ahead {-L['Lahead20']/ref:+.5f}  behind {L['Lbehind20']/ref:+.5f}  self-force {L['Fself_level']/ref:+.5f}   predicted self-force (v/c^2) <cos^2/(1-b^2cos^2)> int rho^2 = {(v/c**2)*((1/np.sqrt(1-(v/c)**2)-1)/(v/c)**2 if v else 0.5)/(4*np.pi*9)/ref:+.5f}")
# ---------------- plots
def loadd(fn):
    a = np.fromfile(fn).reshape(301, 301, 3); return a[:, :, 0], a[:, :, 1], a[:, :, 2]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for a_, (fn, ttl) in zip(ax, ((O+'dump_wave_g0_v0.3.bin', 'wave layer, no damping, sink at 0.6 c'), (O+'dump_wave_g0.03_v0.15.bin', 'wave layer, damping 0.03/step, sink at 0.3 c'), (O+'dump_diff_v0.15.bin', 'diffusion layer, D = 0.2, 0.15 cells/step'))):
    if not os.path.exists(fn): continue
    u, gx, gy = loadd(fn); g = np.hypot(gx, gy)
    X = np.arange(-150, 151)
    im = a_.pcolormesh(X, X, np.log10(g.T + 1e-12), shading='auto', cmap='viridis', vmin=-4, vmax=-1)
    a_.streamplot(X, X, gx.T, gy.T, color='w', density=0.9, linewidth=0.6, arrowsize=0.6)
    a_.set_title(ttl, fontsize=10); a_.set_xlabel('cells ahead of the sink (motion is to the right)'); a_.set_aspect('equal'); a_.set_xlim(-100, 100); a_.set_ylim(-100, 100)
    plt.colorbar(im, ax=a_, label='log10 |T current|')
ax[0].set_ylabel('cells')
plt.tight_layout(); plt.savefig('../checks3/e1_wake_maps.png', dpi=110); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
gs = sorted({k[2] for k in fft if k[0] == 'wave' and 0 < k[2] <= 0.1})
for v, col in ((0.05, 'C0'), (0.15, 'C1'), (0.3, 'C2')):
    F = [-fft[('wave', v, g)]['Fself_cur']/ref for g in gs]
    lagf = [np.degrees(np.arctan2(-fft[('wave', v, g)]['C20'][2], -fft[('wave', v, g)]['C20'][3])) for g in gs]
    ax[0].loglog(gs, F, '-', color=col, label=f'v = {v/c:.1f} c (steady state)'); ax[1].loglog(gs, np.abs(lagf), '-', color=col, label=f'v = {v/c:.1f} c')
    for k, (rows, o) in res.items():
        if k[0] == 'wave' and k[1] == v and k[2] > 0:
            ax[0].loglog([k[2]], [-o[4][0]/ref], 'o', color=col); ax[1].loglog([k[2]], [abs(np.degrees(np.arctan2(-o[2][0], -o[3][0])))], 'o', color=col)
ax[0].loglog(gs, [10*g for g in gs], 'k:', label='slope 1'); ax[0].set_xlabel('damping rate gamma (per step)'); ax[0].set_ylabel('drag on the sink / static pull at 20 cells')
ax[0].set_title('drag on a uniformly moving sink (current reading)'); ax[0].legend(fontsize=8)
ax[1].set_xlabel('damping rate gamma (per step)'); ax[1].set_ylabel('lag angle of the pull at 20 cells abeam (deg)'); ax[1].set_title('aberration of the pull'); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig('../checks3/e1_drag_vs_damping.png', dpi=110); plt.close()
print("\nplots: e1_wake_maps.png, e1_drag_vs_damping.png")
