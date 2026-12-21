"""Tiny feasibility checks behind the edge-case test list (not the tests themselves).
A  photon burns over a cosmological path (regime P, rate linear in energy)
B  one reading function f(tally): shadow, ring frequency, eikonal damping, ISCO for f = exp(-U + c U^3)
D  size of the uniform-universe tally
"""
import math
import numpy as np
from scipy.optimize import brentq, minimize_scalar
hbar, c, eV, m0c2 = 1.0546e-34, 2.998e8, 1.602e-19, 931.5e6
print("A. photon burns")
for R0 in (1e-9, 1e-7, 5e-5):
    kick = hbar * c / R0 / eV
    print(f"  R0={R0:.0e} m: kick {kick:.3g} eV/c; 1 keV photon deflected {kick/1e3*206265:.3g} arcsec")
t = 4.0e17
for E in (2.0, 1e3, 7e3):
    n = E / m0c2 * t
    print(f"  E={E:g} eV over {t:.1e} s: burns = {n:.3g} x s1; at s1=5.71e-12: {n*5.71e-12:.3g}; s1 for 10% burned: {0.1/n:.2e}")
print("  regime G (quadratic in mass): 1 keV photon, lambda=5.2e-13:", (1e3 / m0c2) ** 2 * t * 5.2e-13)

print("B. metric -F dt^2 + (1/F)(dr^2 + r^2 dOmega^2), F = f^2")
def obs(c2, c3):
    F = lambda r: np.exp(2 * (-1 / r + c2 / r**2 + c3 / r**3)); H = lambda r: 1 / F(r); R2 = lambda r: H(r) * r * r
    d = lambda fn, r, h=1e-5: (fn(r + h) - fn(r - h)) / (2 * h)
    d2 = lambda fn, r, h=1e-4: (fn(r + h) - 2 * fn(r) + fn(r - h)) / h**2
    b = lambda r: np.sqrt(R2(r) / F(r))
    rc = minimize_scalar(b, bounds=(0.8, 10), method='bounded', options=dict(xatol=1e-12)).x; bc = b(rc)
    V = lambda r: F(r) / H(r) * (1 - bc * bc * F(r) / R2(r)); ly = np.sqrt(d2(V, rc) / 2)
    Om2 = lambda r: d(F, r) / d(R2, r); L2 = lambda r: R2(r)**2 * Om2(r) / (F(r) - R2(r) * Om2(r))
    ris = minimize_scalar(L2, bounds=(rc * 1.3, 20), method='bounded', options=dict(xatol=1e-12)).x
    return np.array([bc, 1 / bc, ly, np.sqrt(Om2(ris))])
GR = np.array([3 * math.sqrt(3), 1 / (3 * math.sqrt(3)), 1 / (3 * math.sqrt(3)), 6**-1.5])
print("  model as is, ratios to GR (shadow, ring freq, damping, ISCO freq):", np.round(obs(0, 0) / GR, 4))
c3 = brentq(lambda x: obs(0, x)[0] - GR[0], -1, 1)
print(f"  U^3 knob (beta stays 1) tuned to GR shadow, c3 = {c3:.4f}:", np.round(obs(0, c3) / GR, 4))
c2 = brentq(lambda x: obs(x, 0)[0] - GR[0], -0.5, 0.5)
print(f"  U^2 knob tuned to GR shadow, c2 = {c2:.4f} (but beta = 1 + c2, excluded):", np.round(obs(c2, 0) / GR, 4))
print("D. central potential of a uniform sphere of Hubble radius / c^2 = 0.75 Omega_m:", 0.75 * 0.3, "today;", 0.75, "matter era")
