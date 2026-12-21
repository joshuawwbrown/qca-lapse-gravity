import numpy as np
from scipy.integrate import quad, solve_ivp
# shell model with s = 1 and time-varying creation: dr/dt = Hc r + u, du/dt = -GM/r^2 - Hc u  =>  r''/r = (Hc' + Hc^2) - GM/r^3
# so the data fix only Q = Hc' + Hc^2 = -(4 pi G/3) rho_de (1 + 3w)  (Riccati equation for Hc: one free constant)
def E2(z, Om, w0, wa):
    a = 1/(1+z); f = a**(-3*(1+w0+wa))*np.exp(-3*wa*(1-a)); return Om*(1+z)**3 + (1-Om)*f, f
def Q(z, Om, w0, wa):
    a = 1/(1+z); f = E2(z, Om, w0, wa)[1]; w = w0 + wa*(1-a); return -(1-Om)*f*(1+3*w)/2          # in units of H0^2
for name, Om, w0, wa in (("LCDM", 0.30, -1, 0), ("DESI+CMB+Pantheon+", 0.311, -0.838, -0.62), ("DESI+CMB+DESY5", 0.319, -0.752, -0.86), ("DESI+CMB+Union3", 0.327, -0.667, -1.09)):
    print(f"{name:20s} Q/H0^2 at z=0, 0.5, 1, 2, 5: " + ", ".join(f"{Q(z, Om, w0, wa):.3f}" for z in (0, 0.5, 1, 2, 5)) + f";  w crosses -1 at z = {('%.2f' % (1/(1-(-1-w0)/wa)-1)) if wa else '-'}")
# Riccati family for one fit: integrate Hc backwards from today with different Hc(today); all give the same r(t)
Om, w0, wa = 0.319, -0.752, -0.86
def rhs(lna, y):
    z = np.exp(-lna) - 1; H = np.sqrt(E2(z, Om, w0, wa)[0]); return [(Q(z, Om, w0, wa) - y[0]**2)/H]      # dHc/dlna
for hc0 in (0.5, 0.65, 0.8, 1.0):
    s = solve_ivp(rhs, [0, np.log(1/3.5)], [hc0], rtol=1e-9, dense_output=True)
    print(f"   Hc(today)/H0 = {hc0}: Hc/H0 at z = 0.5, 1, 2, 2.5: " + ", ".join(f"{s.sol(np.log(1/(1+z)))[0]:+.3f}" for z in (0.5, 1, 2, 2.5)))
# streaming of matter through the cells in the constant-rate (round 4) solution: u = (H - Hc) x proper distance from us at emission
Om = 0.3; Hc = np.sqrt(1-Om); E = lambda z: np.sqrt(Om*(1+z)**3 + 1 - Om + 9.2e-5*(1+z)**4)
for z in (0.5, 1, 2, 3, 1100):
    d = quad(lambda x: 1/E(x), 0, z, limit=200)[0]/(1+z); print(f"   z={z}: proper distance then {d:.4f} c/H0, H/H0 {E(z):.1f}, speed through cells u/c = {(E(z)-Hc)*d:.2f}")
print("   today: u = (1 - %.3f) H0 r, reaching c at r = %.1f c/H0;  per-cell birth interval 1/(3 Hc) = %.2f Gyr, 1/(3 H0) = %.2f Gyr (H0 = 67.4)" % (Hc, 1/(1-Hc), 977.8/67.4/3/Hc, 977.8/67.4/3))
