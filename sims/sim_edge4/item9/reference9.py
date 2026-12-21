"""Item 9 reference: n particles over m modes as a dense wavefunction psi[i1, ..., in] (numpy only).

Independent of every engine: it never imports one.  Bosons = symmetrised psi, fermions = antisymmetrised psi,
distinguishable = neither.  A linear-optics element is a one-particle unitary applied to every index; a burn is a
diagonal factor that depends on the occupation number of one mode.  The closed forms (permanent, determinant) are
computed separately in perm_prob / det_prob and compared with the wavefunction route in run9.py.
"""
import itertools
import math

import numpy as np


def bs(T):
    t, r = math.sqrt(T), math.sqrt(1.0 - T)
    return np.array([[t, 1j*r], [1j*r, t]])


def tritter():
    w = np.exp(2j*np.pi/3)
    return np.array([[1, 1, 1], [1, w, w*w], [1, w*w, w]])/np.sqrt(3)


def embed(U, modes, m):
    """U acting on the listed modes of an m-mode space."""
    out = np.eye(m, dtype=complex)
    for a, i in enumerate(modes):
        for b, j in enumerate(modes):
            out[i, j] = U[a, b]
    return out


class State:
    def __init__(self, m, singles, stats):
        """singles: one length-m vector per particle (its one-particle state); stats 'bose' | 'fermi' | 'dist'."""
        self.m, self.n, self.stats = m, len(singles), stats
        psi = np.zeros((m,)*self.n, complex)
        base = singles[0]
        for v in singles[1:]:
            base = np.multiply.outer(base, v)
        if stats == 'dist':
            psi = np.array(base, complex)
        else:
            for perm in itertools.permutations(range(self.n)):
                sign = 1.0
                if stats == 'fermi':
                    inv = sum(1 for i in range(self.n) for j in range(i + 1, self.n) if perm[i] > perm[j])
                    sign = -1.0 if inv % 2 else 1.0
                psi = psi + sign*np.transpose(base, perm)
        nrm = np.sqrt(np.sum(np.abs(psi)**2))
        self.psi = psi/nrm if nrm > 0 else psi

    def apply(self, U):
        for ax in range(self.n):
            self.psi = np.moveaxis(np.tensordot(U, self.psi, axes=([1], [ax])), 0, ax)
        return self

    def occupation(self, mode):
        occ = np.zeros((self.m,)*self.n, int)
        for ax in range(self.n):
            shape = [1]*self.n
            shape[ax] = self.m
            occ = occ + (np.arange(self.m) == mode).astype(int).reshape(shape)
        return occ

    def burn(self, mode, b, sm, hit):
        """Kraus factor of one burn draw on one mode: p = b + sm * n."""
        p = b + sm*self.occupation(mode)
        self.psi = self.psi*np.sqrt(p if hit else 1.0 - p)
        return self

    def norm2(self):
        return float(np.sum(np.abs(self.psi)**2))

    def copy(self):
        s = State.__new__(State)
        s.m, s.n, s.stats, s.psi = self.m, self.n, self.stats, self.psi.copy()
        return s

    def dist(self, key, weight=1.0):
        """{key(sorted tuple of occupied modes): probability}; weight multiplies (branch probability bookkeeping)."""
        out = {}
        for idx in itertools.product(range(self.m), repeat=self.n):
            p = abs(self.psi[idx])**2*weight
            if p > 0:
                k = key(tuple(sorted(idx)))
                out[k] = out.get(k, 0.0) + p
        return out


# ---------------------------------------------------------------------- closed forms
def perm(M):
    n = len(M)
    return sum(np.prod([M[i, p[i]] for i in range(n)]) for p in itertools.permutations(range(n)))


def perm_prob(U, ins, outs):
    """bosons: probability of the output mode multiset `outs` given the input multiset `ins`."""
    M = U[np.ix_(list(outs), list(ins))]
    f = 1.0
    for lst in (ins, outs):
        for v in set(lst):
            f *= math.factorial(list(lst).count(v))
    return abs(perm(M))**2/f


def det_prob(U, ins, outs):
    if len(set(outs)) < len(outs):
        return 0.0
    return abs(np.linalg.det(U[np.ix_(list(outs), list(ins))]))**2


def multisets(m, n):
    return list(itertools.combinations_with_replacement(range(m), n))
