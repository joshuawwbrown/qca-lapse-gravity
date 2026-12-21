"""Splice rules, copied unchanged from sim_splice/s_lib.py (that folder is not touched): profile, isometry, block_raw, zigzag,
fix_exp, rule_block.  rule = 'S-<lin|cos|gauss>-<L>' or 'reflect' (no splice: the inserted cell turns its down-mover into its up-mover)."""
import numpy as np
import scipy.linalg as sl
from scipy.special import ndtr

GAUSS_Z = 10.0


def profile(name, u):
    if name == 'lin':
        return u
    if name == 'cos':
        return u - np.sin(2*np.pi*u)/(2*np.pi)
    if name == 'gauss':
        a = ndtr(-GAUSS_Z/2)
        return (ndtr(GAUSS_Z*(u - 0.5)) - a)/(1 - 2*a)
    raise ValueError(name)


def isometry(name, L):
    i = np.arange(L + 1)
    x = i - profile(name, i/L)
    A = np.maximum(0.0, 1 - np.abs(x[:, None] - np.arange(L)[None, :]))
    ev, U = np.linalg.eigh(A.T @ A)
    V = A @ (U*ev**-0.5) @ U.T
    n = sl.null_space(V.T)[:, 0]
    return V, n, x


def block_raw(V, n):
    L = V.shape[1]
    J = np.zeros((2*L + 1, 2*L + 1))
    J[:L + 1, :L], J[:L + 1, L:], J[L + 1:, L:] = V, np.outer(n, n), V.T
    return J


def zigzag(L):
    return np.array([(k//2 if k % 2 == 0 else L + 1 + k//2) for k in range(2*L + 1)])


def fix_exp(J, iters=200):
    N = J.shape[0]
    zz = zigzag((N - 1)//2)
    v = (J @ np.ones(N))[zz]
    kap = np.zeros(N - 1)
    idx = np.arange(N - 1)
    best = (np.inf, None, None)
    for _ in range(iters):
        K = np.zeros((N, N))
        K[idx + 1, idx], K[idx, idx + 1] = kap, -kap
        E = sl.expm(K)
        r = 1 - E @ v
        res = np.abs(r).max()
        if res < best[0]:
            best = (res, E, kap.copy())
        if res < 2e-15:
            break
        kap = kap - np.cumsum(r)[:-1]
    Ez = np.zeros((N, N))
    Ez[np.ix_(zz, zz)] = best[1]
    return Ez @ J, best[2]


_cache = {}


def rule_block(rule):
    """J (inputs: up-movers of the L parents, down-movers of the L+1 children -> outputs: up-movers of the children, down-movers of
    the parents) and L.  'reflect': L = 0, J = [[1]]."""
    if rule in _cache:
        return _cache[rule]
    if rule == 'reflect':
        _cache[rule] = (np.ones((1, 1)), 0)
        return _cache[rule]
    _s, name, L = rule.split('-')
    L = int(L)
    V, n, _x = isometry(name, L)
    J, _kap = fix_exp(block_raw(V, n))
    assert np.abs(J @ J.T - np.eye(2*L + 1)).max() < 1e-10
    assert np.abs(J @ np.ones(2*L + 1) - 1).max() < 1e-12
    _cache[rule] = (J, L)
    return _cache[rule]


def sources(rule):
    """static single-pass sources for a uniform up-mover of amplitude 1 on the parents and nothing from above:
    du = (up-movers of the children) - 1, dd = down-movers of the parents."""
    J, L = rule_block(rule)
    out = J @ np.concatenate([np.ones(L), np.zeros(L + 1)])
    return out[:L + 1] - 1.0, out[L + 1:]
