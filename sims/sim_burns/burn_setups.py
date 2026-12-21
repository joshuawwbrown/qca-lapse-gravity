"""Worlds for the burn tests, plus record -> outcome-key functions.
A record function takes (engine, rng); rng is None for exact enumeration (no read noise)."""
import cmath
import math
from functools import partial

import _paths  # noqa: F401
from engine import BeamSplitter, Mirror, PhaseShifter, E, N, W, STAT
from setups import analyser, R, rec_sides, SQ2, H_, V_
from burn_engine import BurnWorld, meter_hits, meter_count, meter_reading

READ_SIGMA = 0.05     # meter read noise, in units of "one unit mass at the target cell"
ADC_STEP = 0.1        # meter quantisation step, same units


def _alice(eng, side='A'):
    for (_t, name, o, _q) in eng.events:
        s, val = name.split(':')
        if s == side and o:
            return val
    return 'none'


def rec_meters(eng, rng, names, alice=True, det_side=None, mode='hits'):
    """Key = (Alice's outcome, Bob's data).  mode 'hits': the exact burn record inside the named
    meters; 'reading': (binned noisy reading of the first meter, raw footprint count)."""
    ms = [m for m in eng.meters if m.name in names]
    key = []
    if alice:
        key.append(_alice(eng))
    if mode == 'hits':
        key.append(tuple(meter_hits(eng, m) for m in ms))
    else:
        m = ms[0]
        key.append(round(meter_reading(eng, m, rng, READ_SIGMA, ADC_STEP) / ADC_STEP))
        key.append(meter_count(eng, m))
    if det_side:
        key.append(_alice(eng, det_side))
    return tuple(key)


# ------------------------------------------------------------------ B1a: one mass, two far sites
def twosite_world(mode, tA=1, b=0.2, s=0.3, T=6, D=20, radius=0, t0=0, t1=None, keymode='hits'):
    """Mass in (|A> + |B>)/sqrt2, sites D cells apart (D > T: everything Bob records is
    outside the light cone of Alice's act).  Alice's detector sits one cell West of A.
    mode: 'nodet' (no detector), 'never' (detector, mass never sent in), 'settle' (her copy is
    released into the detector at tick tA).  Bob's meter is centred on B."""
    assert D > T, 'Bob must stay spacelike to Alice'
    cy = radius + 1
    w = BurnWorld(D + 2 * radius + 8, 2 * radius + 3, T, b, s)
    w.massive('mass', 1.0)
    A, B = (3, cy), (3 + D, cy)
    w.source(0, ['mass'], {((A[0], A[1], STAT, 0),): SQ2, ((B[0], B[1], STAT, 0),): SQ2})
    if mode != 'nodet':
        w.detector((2, cy), 'A:hit')
    if mode == 'settle':
        w.release(tA, A, W)
    w.meter('B', B, t0, T - 1 if t1 is None else t1, radius)
    return w, partial(rec_meters, names=('B',), mode=keymode)


# ------------------------------------------------------------------ B1b: photon-mass pair
def epr_world(alice, a=0.0, kA=1, b=0.2, s=0.3, T=6, radius=0, keymode='hits'):
    """(|H>|mass at B1> + |V>|mass at B2>)/sqrt2.  Alice may analyse the photon at angle a
    (resolving at tick kA + 2) or let it go.  Bob's sites B1, B2 are two cells apart."""
    sx, sy = 10, max(3, radius + 1)
    w = BurnWorld(30 + radius, 2 * sy + 1, T, b, s)
    w.massive('mass', 1.0)
    B1, B2 = (22, sy), (24, sy)
    w.source(0, ['photon', 'mass'],
             {((sx, sy, W, H_), (B1[0], B1[1], STAT, 0)): SQ2,
              ((sx, sy, W, V_), (B2[0], B2[1], STAT, 0)): SQ2})
    if alice:
        analyser(w, (sx - kA, sy), W, R(-a), 'A')
    if alice:   # Alice resolves at tick kA + 2 at x >= sx - kA - 3; light needs the gap to reach Bob
        assert (kA + 2) + (B1[0] - radius) - (sx - kA - 1) > T - 1, 'Bob must stay spacelike to Alice'
    if radius == 0:
        w.meter('B1', B1, 0, T - 1, 0)
        w.meter('B2', B2, 0, T - 1, 0)
        names = ('B1', 'B2')
    else:
        w.meter('B1', B1, 0, T - 1, radius)
        names = ('B1',)
    return w, partial(rec_meters, names=names, mode=keymode)


# ------------------------------------------------------------------ B2: hold, then interfere
HOLD_U, HOLD_L, HOLD_BS = (3, 4), (4, 3), (4, 4)


def hold_world(K, phi=0.0, b=0.2, s=0.1, mass=1.0, branch='both', radius=0, keymode='hits'):
    """(|U> + e^{i phi}|L>)/sqrt2 held for K ticks (burns at ticks 0..K-1), then both copies are
    released into a 50/50 beam splitter (U travelling East, L North) and detected one cell on.
    branch 'U' / 'L' puts the whole mass in one site (for the record distributions P(r|U), P(r|L)).
    radius 0: one-cell meters on U and L.  radius > 0: one finite-resolution meter on U."""
    w = BurnWorld(8, 8, K + 3, b, s)
    w.massive('mass', mass)
    U, L = HOLD_U, HOLD_L
    lu, ll = (U[0], U[1], STAT, 0), (L[0], L[1], STAT, 0)
    if branch == 'both':
        terms = {(lu,): SQ2, (ll,): SQ2 * cmath.exp(1j * phi)}
    else:
        terms = {((lu if branch == 'U' else ll),): 1.0}
    w.source(0, ['mass'], terms)
    w.release(K, U, E)
    w.release(K, L, N)
    w.put(HOLD_BS, BeamSplitter(0.5, '/'))
    w.detector((5, 4), 'P:DE')
    w.detector((4, 5), 'P:DN')
    if radius == 0:
        w.meter('U', U, 0, K - 1, 0)
        w.meter('L', L, 0, K - 1, 0)
        names = ('U', 'L')
    else:
        w.meter('U', U, 0, K - 1, radius)
        names = ('U',)
    return w, partial(rec_meters, names=names, alice=False, det_side='P', mode=keymode)


# ------------------------------------------------------------------ B3: photon in a burning world
def photon_mz_burning_world(phi, b=0.2, s=0.3):
    """Compact photon Mach-Zehnder (same topology as sim_quantum's mz_world: phase in the
    reflected arm, which enters BS2 horizontally) next to a mass that sits in a two-site
    superposition and burns on every tick."""
    w = BurnWorld(8, 6, 6, b, s)
    w.massive('mass', 1.0)
    w.source(0, ['photon'], {((1, 1, E, H_),): 1.0})
    w.put((2, 1), BeamSplitter(0.5, '/'))
    w.put((2, 2), PhaseShifter(phi))
    w.put((2, 3), Mirror('/'))
    w.put((4, 1), Mirror('/'))
    w.put((4, 3), BeamSplitter(0.5, '/'))
    w.detector((5, 3), 'P:DE')
    w.detector((4, 4), 'P:DN')
    w.source(0, ['mass'], {((6, 1, STAT, 0),): SQ2, ((6, 4, STAT, 0),): SQ2})

    def rec(eng, rng):
        return rec_sides(eng, ('P',))
    return w, rec
