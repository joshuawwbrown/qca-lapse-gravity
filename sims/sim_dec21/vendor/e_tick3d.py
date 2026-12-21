"""copy of the tick definitions of sim_dec20_E/e_census.py (lines 2-56, without the report helper)"""
import itertools, math
import numpy as np

s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0 + 0j, -1.0])]
Z2, I2, I4 = np.zeros((2, 2)), np.eye(2), np.eye(4, dtype=complex)
AL = [np.block([[Z2, m], [m, Z2]]) for m in s]
BE = np.block([[I2, Z2], [Z2, -I2]]).astype(complex)
X5 = AL[0] @ AL[1] @ AL[2] @ BE
X5 = X5/np.sqrt((X5 @ X5)[0, 0])                       # phase so that X5^2 = 1
assert np.abs(X5 - X5.conj().T).max() < 1e-12 and np.abs(X5 @ X5 - I4).max() < 1e-12
for M in AL + [BE]:
    assert np.abs(M @ X5 + X5 @ M).max() < 1e-12


def rot(ax, ang):
    ang = np.asarray(ang, float)[..., None, None]
    return np.cos(ang)*I4 - 1j*np.sin(ang)*ax


def G2(k, rho, d, Rm):
    def g(kk):
        return rot(AL[d], kk/2) @ rot(Rm, rho + 0*kk) @ rot(AL[d], -kk/2) @ rot(Rm, -rho + 0*kk)
    return g(k) @ g(-k)


def tick(k, th, kind='T0', rho=0.0):
    """k: array (..., 3).  kind: 'T0', 'T1', 'wilson', 'twisted' (the last two = T0 with gadgets)"""
    k = np.asarray(k, float)
    U = np.broadcast_to(I4, k.shape[:-1] + (4, 4))
    C = rot(BE, th + 0*k[..., 0])
    if kind.startswith('pal'):          # POST-HOC: palindromic order  Sx C Sy C Sz C  C Sz C Sy C Sx  (reads the same backwards), gadgets applied first
        for d in range(3):
            if kind != 'pal':
                U = G2(k[..., d], rho, d, BE if kind == 'pal+wilson' else X5) @ U
        Sd = [rot(AL[d], k[..., d]) for d in range(3)]
        for d in (0, 1, 2):
            U = C @ Sd[d] @ U
        for d in (2, 1, 0):
            U = Sd[d] @ C @ U
        return U
    for d in range(3):
        S = rot(AL[d], k[..., d])
        if kind == 'T1':
            U = S @ C @ U
            continue
        if kind in ('wilson', 'twisted'):
            U = G2(k[..., d], rho, d, BE if kind == 'wilson' else X5) @ U
        U = S @ C @ S @ C @ U
    return U


def phases(k, th, kind='T0', rho=0.0):
    return np.sort(np.angle(np.linalg.eigvals(tick(k, th, kind, rho))), axis=-1)
