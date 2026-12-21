"""Band scan made BEFORE the pre-registration (free walk only, no seam): placement and rho_y of the y gadget."""
import math, numpy as np, y_gadget as YG
n = 96
ks = np.linspace(-math.pi, math.pi, n, endpoint=False)
out = []
def scan(th, rx, ry, place):
    E = np.array([[YG.energy(a, b, th, rx, ry, place) for b in ks] for a in ks])
    gam = (np.abs(ks)[:, None] < math.pi/4) & (np.abs(ks)[None, :] < math.pi/4)
    gap = E[~gam].min()
    h = 1e-3
    e0 = YG.energy(0, 0, th, rx, ry, place)
    cx = math.sqrt(max(YG.energy(h, 0, th, rx, ry, place)**2 - e0**2, 0))/h
    cy = math.sqrt(max(YG.energy(0, h, th, rx, ry, place)**2 - e0**2, 0))/h
    cd = math.sqrt(max(YG.energy(h/math.sqrt(2), h/math.sqrt(2), th, rx, ry, place)**2 - e0**2, 0))/h
    pts = {nm: YG.energy(a, b, th, rx, ry, place) for nm, (a, b) in dict(X=(math.pi, 0), Y=(0, math.pi), M=(math.pi, math.pi), H=(math.pi/2, math.pi/2)).items()}
    return gap, e0, cx, cy, cd, pts
for place in 'AB':
    for rx, ry in ((-0.3, -0.3), (-0.3, 0.3), (-0.3, -0.2), (-0.3, -0.4), (-0.3, 0.0)):
        for th in (0.0, 0.0125, 0.05):
            gap, e0, cx, cy, cd, pts = scan(th, rx, ry, place)
            s = (f"place {place} rho_x {-rx:+.2f} rho_y {-ry:+.2f} th {th:<7}: E0 - 4th {e0 - 4*th:+.1e}  gap outside the G box {gap:.4f}  cx {cx:.5f} cy {cy:.5f} c45 {cd:.5f} "
                 f"cx/cy - 1 {cx/cy - 1:+.2e}  " + ' '.join(f'E({k}) {v:.4f}' for k, v in pts.items()))
            print(s, flush=True); out.append(s)
open('results/scan.txt', 'w').write('\n'.join(out) + '\n')
