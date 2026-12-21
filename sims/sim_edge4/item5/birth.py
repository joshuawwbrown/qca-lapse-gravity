"""Item 5a: what amplitudes do when a cell is born on a link between two parents.

A birth maps the two parents' amplitudes (p1, p2) to three amplitudes (parent 1, newborn, parent 2); it acts alike on
every amplitude component the cells hold (right-mover, left-mover, internal states).  Rules:
  'iso'       (a p1 - e p2, b (p1 + p2), a p2 - e p1) with a^2 + b^2 + e^2 = 1 and b^2 = 2 a e: an isometry
  'copy'      (p1, (p1 + p2)/2, p2): parents keep, the newborn copies the mean
  'bud'       (p1, p1, p2): the newborn copies the parent it buds from
  'posshare'  (s p1, b (p1 + p2), s p2): shares density with positive weights only
  'isovol'    (added after the first run, see thresholds.AMENDMENTS) the isometry that knows the parents' measures.
              Each cell keeps a volume V; the newborn takes q from each parent.  The uniform-density pair
              (sqrt V1, sqrt V2) goes to (sqrt(V1 - q), sqrt(2q), sqrt(V2 - q)) and the orthogonal pair goes to the
              vector with nothing in the newborn.  With V1 = V2 it is 'iso' with v/V = 2q/V.  On the ring a cell is
              a parent twice per generation and gives a quarter of its generation-start volume each time, so every
              cell ends each generation with the same volume.
"""
import math

import numpy as np


def coeffs(vfrac=2/3):
    """vfrac = v/V: newborn volume over parent volume (parents go V -> V - v/2 each)."""
    s = math.sqrt(1.0 - vfrac/2.0)
    b = math.sqrt(vfrac)/2.0
    e = (math.sqrt(s*s + 2*b*b) - s)/2.0
    return dict(a=s + e, b=b, e=e, s=s)


def matrix(rule, vfrac=2/3):
    c = coeffs(vfrac)
    if rule == 'iso':
        return np.array([[c['a'], -c['e']], [c['b'], c['b']], [-c['e'], c['a']]])
    if rule == 'copy':
        return np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    if rule == 'bud':
        return np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    if rule == 'posshare':
        return np.array([[c['s'], 0.0], [c['b'], c['b']], [0.0, c['s']]])
    raise ValueError(rule)


def matrix_vol(V1, V2, q):
    """Isometry for parents of unequal volume (see 'isovol' above)."""
    u = np.array([math.sqrt(V1), math.sqrt(V2)])
    w = np.array([math.sqrt(V1 - q), math.sqrt(2*q), math.sqrt(V2 - q)])
    n = math.sqrt(V1 + V2)
    up = np.array([-u[1], u[0]])/n
    wp = np.array([-w[2], 0.0, w[0]])/math.sqrt(w[0]**2 + w[2]**2)
    return np.outer(w/n, u/n) + np.outer(wp, up)


def give_birth(arr, i, M, axis=0):
    """Insert a cell between cells i and i+1 (ring) of `arr` along `axis`; returns the new array."""
    a = np.moveaxis(arr, axis, 0)
    n = a.shape[0]
    j = (i + 1) % n
    p1, p2 = a[i].copy(), a[j].copy()
    a = a.copy()
    a[i] = M[0, 0]*p1 + M[0, 1]*p2
    a[j] = M[2, 0]*p1 + M[2, 1]*p2
    new = M[1, 0]*p1 + M[1, 1]*p2
    a = np.insert(a, i + 1, new, axis=0)
    return np.moveaxis(a, 0, axis)


class Ring:
    """A ring of cells that grows by births on its links, each link on its own clock phase, carrying light (R, L hop
    every tick) and a two-amplitude matter walk (mix by theta, then hop)."""

    def __init__(self, N0, period, phases, rule='iso', vfrac=2/3, theta=0.3):
        self.rule = rule
        self.M = matrix(rule, vfrac) if rule != 'isovol' else None
        self.vol = np.ones(N0)                       # cell volumes (used by 'isovol' only)
        self.period, self.theta = period, theta
        self.phase = np.array(phases, float)        # phase of link j = (cell j, cell j+1)
        self.gen = np.zeros(N0, int)                 # generation in which link j next gives birth
        self.f = np.zeros((4, N0), complex)          # rows: light R, light L, matter R, matter L
        self.t = 0
        self.births = 0

    def tick(self):
        due = np.nonzero(np.floor((self.gen + self.phase)*self.period).astype(int) == self.t)[0]
        for j in due[::-1]:                          # descending, so earlier indices stay valid
            M = self.M
            if self.rule == 'isovol':
                n = len(self.vol)
                q = 0.25*0.5**self.gen[j]            # a quarter of the generation-start volume from each parent
                jj = (j + 1) % n
                M = matrix_vol(self.vol[j], self.vol[jj], q)
                self.vol[j] -= q
                self.vol[jj] -= q
                self.vol = np.insert(self.vol, j + 1, 2*q)
            self.f = give_birth(self.f, int(j), M, axis=1)
            self.phase = np.insert(self.phase, j + 1, self.phase[j])      # both new links inherit the clock phase
            self.gen[j] += 1
            self.gen = np.insert(self.gen, j + 1, self.gen[j])
            self.births += 1
        R, L, mR, mL = self.f
        c, s = math.cos(self.theta), 1j*math.sin(self.theta)
        mR, mL = c*mR + s*mL, s*mR + c*mL
        self.f = np.array([np.roll(R, 1), np.roll(L, -1), np.roll(mR, 1), np.roll(mL, -1)])
        self.t += 1

    def norms(self):
        p = np.abs(self.f)**2
        return float(p[0].sum() + p[1].sum()), float(p[2].sum() + p[3].sum())
