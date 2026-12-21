import numpy as np, math, sys
from w_gadget import *
n = 96
ks = np.linspace(-math.pi, math.pi, n, endpoint=False)
for th in (0.0, 0.1):
  for rho in (0.0, math.pi/16, math.pi/8, 3*math.pi/16, math.pi/4, 0.5, 0.6, -math.pi/8):
    E = np.array([[energy(kx, ky, th, rho) for ky in ks] for kx in ks])
    KX, KY = np.meshgrid(ks, ks, indexing='ij')
    nearG = (np.abs(KX) < math.pi/4)
    out = E[~nearG].min(); i = np.argmin(np.where(nearG, 9, E)); 
    pts = {nm: energy(a, b, th, rho) for nm, (a, b) in dict(G=(0,0), X=(math.pi,0), Y=(0,math.pi), M=(math.pi,math.pi), H=(math.pi/2,math.pi/2)).items()}
    # speeds near G
    h = 1e-3
    cx = math.sqrt(max(energy(h, 0, th, rho)**2 - pts['G']**2, 0))/h; cy = math.sqrt(max(energy(0, h, th, rho)**2 - pts['G']**2, 0))/h
    det = abs(np.linalg.det(G2(0.7, rho)) - 1)
    print(f"th {th} rho {rho:+.4f}: min E for |kx| >= pi/4: {out:.4f} at ({KX.flat[i]:+.3f},{KY.flat[i]:+.3f}); " + ' '.join(f'{k} {v:.4f}' for k, v in pts.items()) + f"; cx {cx:.5f} cy {cy:.5f}; |det G2 - 1| {det:.1e}")
