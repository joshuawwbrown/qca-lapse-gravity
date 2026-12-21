import numpy as np, math
from w_gadget import *
n = 160
ks = np.linspace(-math.pi, math.pi, n, endpoint=False)
KX, KY = np.meshgrid(ks, ks, indexing='ij')
def gapmap(th, rho):
    C = rot(SZ, th)
    out = np.empty((n, n))
    for i, kx in enumerate(ks):
        A = C @ rot(SX, kx) @ C @ rot(SX, kx) @ C @ G2(kx, rho)
        for j, ky in enumerate(ks):
            U = rot(SY, ky) @ C @ rot(SY, ky) @ A
            out[i, j] = abs(math.acos(max(-1, min(1, (np.trace(U).real)/2))))
    return out
for th in (0.0, 0.0125, 0.05):
    for rho in (-0.1, -0.15, -0.2, -0.25, -0.3, -0.35, -math.pi/8, -0.45):
        E = gapmap(th, rho)
        m = np.where(np.abs(KX) < math.pi/4, 9, E)
        i = np.argmin(m)
        print(f"th {th} rho {rho:+.4f}: doubler gap {m.min():.4f} at ({KX.flat[i]:+.3f},{KY.flat[i]:+.3f}); 4 th = {4*th:.3f}")
