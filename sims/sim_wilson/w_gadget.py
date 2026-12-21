"""Wilson gadget for the coin-world walk (sim_wilson).  p-basis (p1, p2); a = p1 + p2 moves +1 in x, b = p1 - p2 moves -1.
  La(k): a moves +1, b STAYS (a 'lazy' shift; unitary on a ring).   R = exp(+i rho sigma_z)... sign fixed so that the masses add.
  G(k)  = La(k) R La(-k) R^-1           (= a rotation on the bond (a_x, b_x-1) times an on-site rotation)
  G2(k) = G(k) G(-k)                    = 1 + O(k^2);  G2(pi) = exp(-4 i rho sigma_z)
  New tick = Sy C Sy C Sx C Sx C G2  (rightmost first; G2 acts along x only, before the first coin)."""
import numpy as np
SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.diag([1.0 + 0j, -1.0])
I2 = np.eye(2, dtype=complex)


def rot(ax, ang):
    return np.cos(ang)*I2 - 1j*np.sin(ang)*ax


def La(k):
    return np.exp(-0.5j*k)*rot(SX, k/2)


def G2(k, rho):
    R, Ri = rot(SZ, rho), rot(SZ, -rho)          # R = exp(-i rho sz)
    g = lambda kk: La(kk) @ R @ La(-kk) @ Ri
    return g(k) @ g(-k)


def tick(kx, ky, th, rho):
    C = rot(SZ, th)
    return rot(SY, ky) @ C @ rot(SY, ky) @ C @ rot(SX, kx) @ C @ rot(SX, kx) @ C @ G2(kx, rho)


def energy(kx, ky, th, rho):
    ev = np.linalg.eigvals(tick(kx, ky, th, rho))
    return float(np.abs(np.angle(ev)).min())
