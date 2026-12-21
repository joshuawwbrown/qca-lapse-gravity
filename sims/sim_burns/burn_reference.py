"""Independent reference for the burn tests.  Imports neither the engine nor burn_engine and
knows nothing about lattices, packets, boards or tick order.

Everything is ordinary quantum measurement theory for a system with a few orthogonal "where is
the mass" branches and a list of burn draws.  Draw k clicks with probability p[branch][k]
(a number fixed by where that branch puts the mass); its Kraus operators are diagonal in the
branch basis:  K_hit = diag(sqrt p),  K_miss = diag(sqrt(1 - p)).

Physical conventions shared with sim_quantum/reference.py (independently re-implemented):
beam splitter: transmitted keeps its travel direction with amplitude t, reflected gets i r.
"""
import itertools
import math

import numpy as np


def bern(h, p):
    return p if h else 1.0 - p


def record_mixture(weights, probs):
    """Distribution of the click sequence when the branches are not interfered afterwards:
    P(seq) = sum_branch w_branch prod_k Bern(seq_k; p[branch][k]).
    weights: branch probabilities; probs[branch] = list of click probabilities per draw."""
    n = len(probs[0])
    out = {}
    for seq in itertools.product((False, True), repeat=n):
        tot = 0.0
        for w, pr in zip(weights, probs):
            x = w
            for h, p in zip(seq, pr):
                x *= bern(h, p)
            tot += x
        if tot > 0:
            out[seq] = tot
    return out


def count_mixture(weights, probs):
    """Distribution of the number of clicks (Poisson-binomial per branch, mixed)."""
    n = len(probs[0])
    out = np.zeros(n + 1)
    for w, pr in zip(weights, probs):
        d = np.array([1.0])
        for p in pr:
            d = np.convolve(d, [1.0 - p, p])
        out += w * d
    return {k: float(v) for k, v in enumerate(out) if v > 0}


def bhattacharyya(p_u, p_l):
    """Per-draw overlap of the two record distributions = factor by which one draw multiplies
    the coherence between the two branches."""
    return math.sqrt(p_u * p_l) + math.sqrt((1.0 - p_u) * (1.0 - p_l))


def visibility(pairs):
    """pairs: (p_U, p_L) click probabilities for every draw made while the branches differ."""
    v = 1.0
    for pu, pl in pairs:
        v *= bhattacharyya(pu, pl)
    return v


def hold_interference(pairs, phi, T=0.5):
    """Two-branch superposition (|U> + e^{i phi}|L>)/sqrt2, burn draws `pairs` while held, then
    the branches meet on a beam splitter: U enters travelling East, L travelling North.
    Output East ('DE') = t a_U + i r a_L, output North ('DN') = i r a_U + t a_L.
    Returns the joint distribution {(record, detector): prob}."""
    t, r = math.sqrt(T), math.sqrt(1.0 - T)
    a0 = np.array([1.0, np.exp(1j * phi)]) / math.sqrt(2.0)
    out = {}
    for seq in itertools.product((False, True), repeat=len(pairs)):
        a = a0.copy()
        for h, (pu, pl) in zip(seq, pairs):
            a = a * np.array([math.sqrt(bern(h, pu)), math.sqrt(bern(h, pl))])
        pe = abs(t * a[0] + 1j * r * a[1]) ** 2
        pn = abs(1j * r * a[0] + t * a[1]) ** 2
        if pe > 1e-300:
            out[(seq, 'DE')] = pe
        if pn > 1e-300:
            out[(seq, 'DN')] = pn
    return out


def p_de(pairs, phi, T=0.5):
    """Marginal P(DE) without enumerating records: only the coherence factor matters."""
    t, r = math.sqrt(T), math.sqrt(1.0 - T)
    v = visibility(pairs)
    # |t a_U + i r a_L|^2 with a_U = 1/sqrt2, a_L = e^{i phi}/sqrt2, coherence scaled by v
    return 0.5 * (t * t + r * r) + v * (t * r) * (1j * np.exp(1j * phi)).real


def tv(d1, d2):
    keys = set(d1) | set(d2)
    return 0.5 * sum(abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in keys)


def bc_dist(d1, d2):
    return sum(math.sqrt(d1[k] * d2[k]) for k in set(d1) & set(d2))
