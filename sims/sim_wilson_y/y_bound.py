"""POST-HOC (not registered): eigenphases of one tick on a small mesh (40 rows x 40 / 41 columns, walls top and bottom), th = 0.1:
states with |E| below the rest energy 4 th (inside the mass gap), with and without one column start.  results/bound.txt"""
import math, numpy as np, y_mesh as YM, y_prereg as P
TD = YM.TD
out = []
th = 0.1
for rule in ('S-cos-12',):
    for rx, ry in ((0.0, 0.0), (P.RHO, 0.0), (P.RHO, P.RHO)):
        row = []
        for seam in (0, 1):
            mesh = TD.build(2.0/40 if seam else 0.0, 'wall', dict(NY=40, NB=40, SEC=(0, 40)))
            XH, YH = YM.operators(mesh, rule, th, rx, ry)
            U = (YH @ XH).toarray()
            ev, vec = np.linalg.eig(U)
            E = np.abs(np.angle(ev))
            sel = np.where(E < 4*th - 1e-9)[0]
            tot = mesh['tot']
            yy = np.repeat(np.arange(40), mesh['N'])
            desc = []
            for i in sel[np.argsort(E[sel])][:6]:
                d = np.abs(vec[:tot, i])**2 + np.abs(vec[tot:, i])**2
                d /= d.sum()
                desc.append(f"E {E[i]:.4f} (weight in rows 18-21: {d[(yy >= 18) & (yy <= 21)].sum():.2f}, in the 2 rows at each wall: {d[(yy <= 1) | (yy >= 38)].sum():.2f})")
            row.append((len(sel), float(np.abs(np.abs(ev) - 1).max()), desc))
        s = (f"rho ({rx}, {ry}) {rule}: states with |E| < 4 th = {4*th}: without a start {row[0][0]}, with one start {row[1][0]};  largest ||ev| - 1| {max(row[0][1], row[1][1]):.1e}"
             + ''.join('\n      no start: ' + d for d in row[0][2]) + ''.join('\n      one start: ' + d for d in row[1][2]))
        print(s, flush=True); out.append(s)
open('results/bound.txt', 'w').write('\n'.join(out) + '\n')
