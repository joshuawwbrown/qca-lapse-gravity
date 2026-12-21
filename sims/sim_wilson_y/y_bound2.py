"""POST-HOC follow-up of y_bound.py: same mesh with one start (seam between rows 19 and 20); among ALL states with |E| < 4 th,
the largest weight within rows 16..23 and within 2 rows of a wall.  usage: y_bound2.py rho_x rho_y -> results/bound2_<rx>_<ry>.txt"""
import sys, numpy as np, y_mesh as YM
TD = YM.TD
th, rx, ry = 0.1, float(sys.argv[1]), float(sys.argv[2])
mesh = TD.build(2.0/40, 'wall', dict(NY=40, NB=40, SEC=(0, 40)))
XH, YH = YM.operators(mesh, 'S-cos-12', th, rx, ry)
ev, vec = np.linalg.eig((YH @ XH).toarray())
E = np.abs(np.angle(ev)); tot = mesh['tot']; yy = np.repeat(np.arange(40), mesh['N'])
sel = np.where(E < 4*th - 1e-9)[0]
d = np.abs(vec[:tot, sel])**2 + np.abs(vec[tot:, sel])**2
d /= d.sum(0)
ws, ww = d[(yy >= 16) & (yy <= 23)].sum(0), d[(yy <= 1) | (yy >= 38)].sum(0)
i = int(np.argmax(ws))
s = (f"rho ({rx}, {ry}) S-cos-12, th {th}, one start: {len(sel)} states with |E| < 4 th; weight within rows 16..23: largest {ws.max():.3f} (that state: E {E[sel][i]:.4f}, wall weight {ww[i]:.3f}); "
     f"states with more than half their weight there: {(ws > 0.5).sum()}; states with more than half their weight within 2 rows of a wall: {(ww > 0.5).sum()}; uniform would give 0.20")
print(s); open(f'results/bound2_{rx}_{ry}.txt', 'w').write(s + '\n')
