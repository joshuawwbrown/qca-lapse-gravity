"""Lattice geometries for every test, plus record -> outcome-key mapping.
Detector names are 'SIDE:value'.  Coordinates: x to the East, y to the North."""
import math
from functools import partial
from engine import (World, BeamSplitter, Mirror, PhaseShifter, PolUnitary, rotator, PBS,
                    CNOTCell, E, N, W, S, STAT, DXY, REFL)

SQ2 = 1 / math.sqrt(2)
H_, V_ = 0, 1


def _add(c, d, k=1):
    return (c[0] + DXY[d][0] * k, c[1] + DXY[d][1] * k)


def analyser(w, cell, d, U, side, plus='+', minus='-', orient='/'):
    """cell: basis unitary (if U given); next cell: PBS; detectors two cells further on the
    transmitted (H -> plus) and reflected (V -> minus) paths (same tick)."""
    if U is not None:
        w.put(cell, PolUnitary(U))
    pb = _add(cell, d)
    w.put(pb, PBS(orient))
    w.detector(_add(pb, d, 2), f'{side}:{plus}')
    w.detector(_add(pb, REFL[orient][d], 2), f'{side}:{minus}')


def R(th):
    c, s = math.cos(th), math.sin(th)
    return [[c, -s], [s, c]]


U_X = R(-math.pi / 4)
U_Y = [[SQ2, -1j * SQ2], [SQ2, 1j * SQ2]]
HAD = [[SQ2, SQ2], [SQ2, -SQ2]]


# ------------------------------------------------------------------ record functions
def _mult(o):
    return len(o) if isinstance(o, tuple) else int(o)


def rec_sides(eng, sides):
    got = {s: [] for s in sides}
    for (_t, name, o, _q) in eng.events:
        side, val = name.split(':')
        got.setdefault(side, []).extend([val] * _mult(o))
    key = []
    for s in sides:
        v = got[s]
        key.append('none' if not v else (v[0] if len(v) == 1 else 'multi'))
    return tuple(key)


def rec_multi(eng):
    vals = []
    for (_t, name, o, _q) in eng.events:
        vals.extend([name.split(':')[1]] * _mult(o))
    return tuple(sorted(vals))


def rec_swaplin(eng):
    one, four, b = 'none', 'none', []
    for (_t, name, o, _q) in eng.events:
        side, val = name.split(':')
        if side == '1':
            one = val
        elif side == '4':
            four = val
        else:
            b.extend([val] * _mult(o))
    return (one, tuple(sorted(b)), four)


# ------------------------------------------------------------------ 1. beam splitter
def bs_world(T):
    w = World(12, 12, 40)
    w.source(0, ['photon'], {((1, 5, E, H_),): 1.0})
    w.put((5, 5), BeamSplitter(T, '/'))
    w.detector((8, 5), 'P:T')
    w.detector((5, 8), 'P:R')
    return w, partial(rec_sides, sides=('P',))


# ------------------------------------------------------------------ 2. Mach-Zehnder
def mz_world(phi, chis=(), readout=None, release_tick=None, delta=0, upper_phase=True):
    """BS1 (4,2); upper arm column x=4 (phase (4,3), markers (4,4..7)), mirror (4,8);
    lower arm row y=2, mirror (10,2); BS2 (10,8); DE (13,8), DN (10,11).
    One marker (readout case) sits at (4,6) and is released West at release_tick into a
    rotator R(-beta) at (3,6), PBS (2,6), detectors M:m+ (0,6), M:m- (2,4).
    delta = 4 adds a detour to the lower arm (unequal arm lengths)."""
    w = World(16, 14, 60)
    w.source(0, ['photon'], {((1, 2, E, H_),): 1.0})
    w.put((4, 2), BeamSplitter(0.5, '/'))
    w.put((4, 3), PhaseShifter(phi))
    if readout is not None:
        assert len(chis) == 1
        w.marker((4, 6), chis[0])
        w.put((3, 6), rotator(-readout))
        w.put((2, 6), PBS('/'))
        w.detector((0, 6), 'M:m+')
        w.detector((2, 4), 'M:m-')
        w.release(release_tick, (4, 6), W)
    else:
        for k, chi in enumerate(chis):
            w.marker((4, 4 + k), chi)
    w.put((4, 8), Mirror('/'))
    if delta:
        assert delta == 4
        w.put((6, 2), Mirror('\\'))
        w.put((6, 0), Mirror('\\'))
        w.put((8, 0), Mirror('/'))
        w.put((8, 2), Mirror('/'))
    w.put((10, 2), Mirror('/'))
    w.put((10, 8), BeamSplitter(0.5, '/'))
    w.detector((13, 8), 'P:DE')
    w.detector((10, 11), 'P:DN')
    sides = ('P', 'M') if readout is not None else ('P',)
    return w, partial(rec_sides, sides=sides)


# ------------------------------------------------------------------ nested interferometer
def nested_world(phi, theta):
    w = World(16, 13, 60)
    w.source(0, ['photon'], {((1, 2, E, H_),): 1.0})
    w.put((3, 2), BeamSplitter(0.5, '/'))      # BS1
    w.put((6, 2), PhaseShifter(phi))           # outer lower arm
    w.put((12, 2), Mirror('/'))
    w.put((3, 6), Mirror('/'))
    w.put((5, 6), BeamSplitter(0.5, '/'))      # BS_a
    w.put((5, 7), PhaseShifter(theta))         # inner upper sub-arm
    w.put((5, 9), Mirror('/'))
    w.put((8, 6), Mirror('/'))
    w.put((8, 9), BeamSplitter(0.5, '/'))      # BS_b
    w.detector((8, 11), 'P:Din')
    w.put((12, 9), BeamSplitter(0.5, '/'))     # BS2
    w.detector((14, 9), 'P:DE')
    w.detector((12, 11), 'P:DN')
    return w, partial(rec_sides, sides=('P',))


# ------------------------------------------------------------------ 3. Bell / CHSH
def bell_world(a, bob, kA, kB, alice=True, order=None):
    """Source (12,6) emits A West, B East in (|HH>+|VV>)/sqrt2.
    Alice: analyser at angle a starting kA cells West.  Bob: ('pol', b) analyser starting
    kB cells East, or ('mz', phi) polarisation-blind MZ whose BS1 is kB cells East."""
    sx, sy = 12, 6
    w = World(30, 14, 60)
    w.source(0, ['photon', 'photon'],
             {((sx, sy, W, H_), (sx, sy, E, H_)): SQ2, ((sx, sy, W, V_), (sx, sy, E, V_)): SQ2})
    if alice:
        analyser(w, (sx - kA, sy), W, R(-a), 'A')
    if bob[0] == 'pol':
        analyser(w, (sx + kB, sy), E, R(-bob[1]), 'B')
    else:
        bx = sx + kB
        w.put((bx, sy), BeamSplitter(0.5, '/'))
        w.put((bx, sy + 1), PhaseShifter(bob[1]))
        w.put((bx, sy + 3), Mirror('/'))
        w.put((bx + 4, sy), Mirror('/'))
        w.put((bx + 4, sy + 3), BeamSplitter(0.5, '/'))
        w.detector((bx + 6, sy + 3), 'B:B1')
        w.detector((bx + 4, sy + 5), 'B:B2')
    if order == 'BA':
        w.order = [c for c in w.order if w.detectors[c].startswith('B')] + \
                  [c for c in w.order if w.detectors[c].startswith('A')]
    return w, partial(rec_sides, sides=('A', 'B'))


# ------------------------------------------------------------------ GHZ
def ghz_world(bases, ks):
    sx, sy = 12, 4
    w = World(26, 22, 60)
    terms = {((sx, sy, W, H_), (sx, sy, E, H_), (sx, sy, N, H_)): SQ2,
             ((sx, sy, W, V_), (sx, sy, E, V_), (sx, sy, N, V_)): SQ2}
    w.source(0, ['photon'] * 3, terms)
    U = {'x': U_X, 'y': U_Y}
    analyser(w, (sx - ks[0], sy), W, U[bases[0]], '1')
    analyser(w, (sx + ks[1], sy), E, U[bases[1]], '2')
    analyser(w, (sx, sy + ks[2]), N, U[bases[2]], '3', orient='\\')
    return w, partial(rec_sides, sides=('1', '2', '3'))


# ------------------------------------------------------------------ Hong-Ou-Mandel
def hom_world(pol2=H_, delay=0):
    w = World(12, 12, 40)
    w.source(0, ['photon'], {((1, 6, E, H_),): 1.0})
    w.source(delay, ['photon'], {((6, 1, N, pol2),): 1.0})
    w.put((6, 6), BeamSplitter(0.5, '/'))
    w.detector((9, 6), 'P:DE')
    w.detector((6, 9), 'P:DN')
    return w, rec_multi


# ------------------------------------------------------------------ entanglement swapping
def swap_world(a, b, bsm='gate'):
    """S1 (6,10): photon 1 West, photon 2 East.  S2 (12,4): photon 3 North, photon 4 South.
    Photons 2 and 3 meet at (12,10) on the same tick."""
    w = World(18, 16, 60)
    pair = lambda c, d1, d2: {((c[0], c[1], d1, H_), (c[0], c[1], d2, H_)): SQ2,
                              ((c[0], c[1], d1, V_), (c[0], c[1], d2, V_)): SQ2}
    w.source(0, ['photon', 'photon'], pair((6, 10), W, E))
    w.source(0, ['photon', 'photon'], pair((12, 4), N, S))
    analyser(w, (4, 10), W, R(-a), '1')
    analyser(w, (12, 3), S, R(-b), '4')
    if bsm == 'gate':
        w.put((12, 10), CNOTCell(E))
        analyser(w, (13, 10), E, HAD, '2', plus='H', minus='V')
        w.put((12, 12), PBS('\\'))
        w.detector((12, 14), '3:H')
        w.detector((10, 12), '3:V')
        return w, partial(rec_sides, sides=('1', '2', '3', '4'))
    w.put((12, 10), BeamSplitter(0.5, '/'))
    analyser(w, (13, 10), E, None, 'B', plus='EH', minus='EV')     # PBS at (14,10)
    analyser(w, (12, 11), N, None, 'B', plus='NH', minus='NV', orient='\\')
    return w, rec_swaplin


# ------------------------------------------------------------------ cost worlds
def corridor_world(n, chi, superposed, both_arms=False, L=None):
    """Photon E along row 3 through n markers (cells x = 4..4+n-1), detector at the end.
    superposed: a BS at (2,3) also sends a copy along row 6 (mirrored) so the photon is in a
    two-path superposition while it passes the markers; both_arms puts n markers on each."""
    L = L or (n + 8)
    w = World(L + 4, 10, 4 * L + 20)
    w.source(0, ['photon'], {((0, 3, E, H_),): 1.0})
    if superposed:
        w.put((2, 3), BeamSplitter(0.5, '/'))
        w.put((2, 6), Mirror('/'))
    for k in range(n):
        w.marker((4 + k, 3), chi)
        if superposed and both_arms:
            w.marker((4 + k, 6), chi)
    w.detector((L + 2, 3), 'P:D1')
    if superposed:
        w.detector((L + 2, 6), 'P:D2')
    return w, partial(rec_sides, sides=('P',))


def steady_world(period, n_photons, L, env_markers=0, chi=math.pi / 8):
    """A source at (1,5) emits one photon every `period` ticks into a 50/50 BS at (3,5).
    Transmitted copy -> detector L cells away.  Reflected copy -> North, through
    `env_markers` environment packets, into the absorbing lattice edge (never detected)."""
    Hh = 5 + max(env_markers, 4) + 4
    w = World(L + 6, Hh, n_photons * period + L + Hh + 10)
    for k in range(n_photons):
        w.source(k * period, ['photon'], {((1, 5, E, H_),): 1.0})
    w.put((3, 5), BeamSplitter(0.5, '/'))
    for k in range(env_markers):
        w.marker((3, 7 + k), chi)
    w.detector((3 + L, 5), 'P:D')
    return w, partial(rec_sides, sides=('P',))


def env_mz_world(n_photons, period, n_env, chi, seed=0):
    """Steady single photons through an MZ whose two arms contain n_env environment markers
    (shared by all photons, never read out).  Markers on arm cells chosen with fixed seed."""
    import random
    rng = random.Random(seed)
    w = World(16, 14, n_photons * period + 40)
    for k in range(n_photons):
        w.source(k * period, ['photon'], {((1, 2, E, H_),): 1.0})
    w.put((4, 2), BeamSplitter(0.5, '/'))
    w.put((4, 8), Mirror('/'))
    w.put((10, 2), Mirror('/'))
    w.put((10, 8), BeamSplitter(0.5, '/'))
    arm = [(4, y) for y in range(3, 8)] + [(x, 8) for x in range(5, 10)] + \
          [(x, 2) for x in range(5, 10)] + [(10, y) for y in range(3, 8)]
    for c in rng.sample(arm, n_env):
        w.marker(c, chi)
    w.detector((13, 8), 'P:DE')
    w.detector((10, 11), 'P:DN')
    return w, partial(rec_sides, sides=('P',))
