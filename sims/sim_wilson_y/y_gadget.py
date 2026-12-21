"""Wilson gadgets along x AND y for the coin-world walk (sim_wilson_y).  p-basis (p1, p2).
x-movers: a = p1 + p2 (+1), b = p1 - p2 (-1);  y-movers: a = p1 - i p2 (up), b = p1 + i p2 (down).
La_x(k) = e^{-ik/2} rot(SX, k/2), La_y(k) = e^{-ik/2} rot(SY, k/2)  (lazy shifts: a moves one cell, b stays).
g_d(k) = La_d(k) R La_d(-k) R^-1, G2_d(k) = g_d(k) g_d(-k), R = rot(SZ, rho) (w_gadget's convention; the tick of sim_wilson uses rho -> -rho).
PLACE 'A': tick = Sy C Sy C Sx C Sx C G2x G2y     (G2y first)
PLACE 'B': tick = Sy C Sy C G2y Sx C Sx C G2x     (each gadget before its own pair of shifts)"""
import numpy as np
SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.diag([1.0 + 0j, -1.0])
I2 = np.eye(2, dtype=complex)


def rot(ax, ang):
    return np.cos(ang)*I2 - 1j*np.sin(ang)*ax


def G2(k, rho, ax):
    La = lambda kk: np.exp(-0.5j*kk)*rot(ax, kk/2)
    R, Ri = rot(SZ, rho), rot(SZ, -rho)
    g = lambda kk: La(kk) @ R @ La(-kk) @ Ri
    return g(k) @ g(-k)


def tick(kx, ky, th, rx, ry, place='A'):
    C = rot(SZ, th)
    X = rot(SX, kx) @ C @ rot(SX, kx) @ C
    Y = rot(SY, ky) @ C @ rot(SY, ky) @ C
    if place == 'A':
        return Y @ X @ G2(kx, rx, SX) @ G2(ky, ry, SY)
    return Y @ G2(ky, ry, SY) @ X @ G2(kx, rx, SX)


def energy(kx, ky, th, rx, ry, place='A'):
    U = tick(kx, ky, th, rx, ry, place)
    return float(abs(np.arccos(np.clip(np.trace(U).real/2, -1, 1))))
