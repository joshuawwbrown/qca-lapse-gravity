"""Worlds for the photon-burn tests and their record -> outcome-key functions (rng is None in exact enumeration)."""
import cmath
import math
from functools import partial

import _paths4  # noqa: F401
from engine import BeamSplitter, Mirror, PhaseShifter, E, N, W, S, STAT
from setups import SQ2, H_
from burn_setups import _alice
from photon_burn_engine import PhotonBurnWorld, POINT, PLUS, photon_hits, tally_reading, meanshare_reading


def _final_label(eng):
    qs = [q for q in eng.qs.values()]
    if len(qs) != 1:
        return ('closed',)
    amps, _ = eng._conditioned(qs[0])          # entries posted on the last tick (a kick) have not been read yet
    if len(amps) != 1:
        return ('superposed', len(amps))
    (cfg,) = amps.keys()
    return (cfg[0][0], cfg[0][1], cfg[0][2])


# ------------------------------------------------------------------ one photon on a straight path
def straight_world(K, E0=1.0, s=0.3, kernel=None, kick=0.0, meters=(), window=None, keymode='final', floor=0.0):
    """Photon emitted at (4, 8) going East; K ticks.  meters: list of TallyMeter argument tuples/dicts."""
    w = PhotonBurnWorld(K + 22, 17, K, burn_s=s, kernel=kernel or POINT, kick=kick, burn_window=window, photon_floor=floor)
    w.energetic('photon', E0)
    w.source(0, ['photon'], {((4, 8, E, H_),): 1.0})
    for m in meters:
        w.tally_meter(**m)
    return w, partial(rec_straight, keymode=keymode)


def rec_straight(eng, rng, keymode='final'):
    if keymode == 'final':
        return (photon_hits(eng), _final_label(eng))
    if keymode == 'tally':
        return tuple(round(tally_reading(eng, m), 10) for m in eng.tmeters)
    if keymode == 'meanshare':
        return tuple(round(meanshare_reading(eng, m), 10) for m in eng.tmeters)
    if keymode == 'cost':
        return tuple(round(c, 12) for _t, c in eng.cost)
    raise ValueError(keymode)


def mass_world(K, m=1.0, s=0.3, meters=()):
    """A stationary unit of matter at (10, 8) burning under the Plan D rule, read by the same tally meters."""
    w = PhotonBurnWorld(24, 17, K, burn_s=s)
    w.massive('mass', m)
    w.source(0, ['mass'], {((10, 8, STAT, 0),): 1.0})
    for mm in meters:
        w.tally_meter(**mm)
    return w, partial(rec_straight, keymode='tally')


# ------------------------------------------------------------------ no-signalling: one photon, two far arms
def two_arm_world(mode, kA=2, s=0.3, E0=1.0, kernel=None, kick=0.0, T=4, D=12, keymode='hits', phi=0.0, floor=0.0):
    """(|arm A, going West> + |arm B, going East>)/sqrt2, the arms start D cells apart (D > T: Bob's record is
    outside the light cone of Alice's detector).  mode 'nodet' or 'det' (Alice's detector kA cells along arm A).
    Bob's record: every photon burn at x > (the midpoint)."""
    assert D > T + 2, 'Bob must stay spacelike to Alice'
    hgt = 2*(T + 3) + 1
    y = hgt//2
    xA = T + 5
    xB = xA + D
    w = PhotonBurnWorld(xB + T + 6, hgt, T, burn_s=s, kernel=kernel or POINT, kick=kick, photon_floor=floor)
    w.energetic('photon', E0)
    w.source(0, ['photon'], {((xA, y, W, H_),): SQ2, ((xB, y, E, H_),): SQ2*cmath.exp(1j*phi)})
    if keymode == 'meter':                      # Bob looks at one cell on arm B; the floor burns there on every tick
        w.tally_meter(name='bob', at=(xB + 2, y + 3), cells=[(xB + 2, y)], t0=0, t1=T - 1)
    if mode == 'det':
        w.detector((xA - kA, y), 'A:hit')
    xmid = xA + D//2
    bob = frozenset((x, yy) for x in range(xmid + 1, xB + T + 6) for yy in range(hgt))
    return w, partial(rec_two_arm, bob=bob, keymode=keymode)


def rec_two_arm(eng, rng, bob, keymode='hits'):
    a = _alice(eng)
    if keymode == 'hits':
        return (a, photon_hits(eng, bob))
    if keymode == 'count':
        return (a, len(photon_hits(eng, bob)))
    if keymode == 'meter':
        m = eng.tmeters[0]
        return (a, tuple(h for h in photon_hits(eng, m.cells, kicks=False) if m.active(h[0])))
    if keymode == 'meanshare':
        return (a, tuple(sorted((t, c, d, round(e, 9)) for (t, acc) in eng.ms for (c, d), e in acc.items() if c in bob and e > 1e-12)))
    raise ValueError(keymode)


# ------------------------------------------------------------------ interference, arms told apart by direction
def arms_world(phi, K=2, s=0.3, E0=1.0, branch='both', floor=0.0):
    """U runs East along a row, L runs North along a column; they meet on a 50/50 splitter after K ticks.
    Burns are recorded only in the arm cells before the splitter (the which-arm part of the record)."""
    xb = yb = K + 3
    w = PhotonBurnWorld(xb + 4, yb + 4, K + 3, burn_s=s, photon_floor=floor,
                        burn_cells=[(xb - K + t, yb) for t in range(K)] + [(xb, yb - K + t) for t in range(K)])
    w.energetic('photon', E0)
    lu, ll = (xb - K - 1, yb, E, H_), (xb, yb - K - 1, N, H_)
    if branch == 'both':
        terms = {(lu,): SQ2, (ll,): SQ2*cmath.exp(1j*phi)}
    else:
        terms = {((lu if branch == 'U' else ll),): 1.0}
    w.source(0, ['photon'], terms)
    w.put((xb, yb), BeamSplitter(0.5, '/'))
    w.detector((xb + 1, yb), 'P:DE')
    w.detector((xb, yb + 1), 'P:DN')
    return w, rec_interf


def arms_draws(K, s, E0, floor=0.0):
    """reference list: (key, p if the photon is in U, p if in L) for every site, in any order"""
    xb = yb = K + 3
    out = []
    for t in range(K):
        out.append(((t, (xb - K + t, yb), E), floor + s*E0, floor))
        out.append(((t, (xb, yb - K + t), N), floor, floor + s*E0))
    return out


def rec_interf(eng, rng):
    return (photon_hits(eng, kicks=False), _alice(eng, 'P'))


# ------------------------------------------------------------------ interference, parallel arms (same direction)
def parallel_world(phi, delta, Kpar, s=0.3, E0=1.0, kernel=None, window=None, branch='both'):
    """Both arms run East, `delta` rows apart (the lower arm delta cells behind).  The upper arm is turned South by
    a mirror and meets the lower one on a splitter.  Burns only during `window` (ticks while both run East)."""
    y0 = 3
    xm = Kpar + delta + 5
    w = PhotonBurnWorld(xm + 4, y0 + delta + 4, Kpar + delta + 3, burn_s=s, kernel=kernel or PLUS,
                        burn_window=window if window is not None else (0, Kpar - 1))
    w.energetic('photon', E0)
    lu, ll = (xm - Kpar - 1, y0 + delta, E, H_), (xm - Kpar - 1 - delta, y0, E, H_)
    if branch == 'both':
        terms = {(lu,): SQ2*cmath.exp(1j*phi), (ll,): SQ2}
    else:
        terms = {((lu if branch == 'U' else ll),): 1.0}
    w.source(0, ['photon'], terms)
    w.put((xm, y0 + delta), Mirror('\\'))
    w.put((xm, y0), BeamSplitter(0.5, '\\'))
    w.detector((xm + 1, y0), 'P:DE')
    w.detector((xm, y0 - 1), 'P:DN')          # the South port; named DN to match the reference's second output
    return w, rec_interf


def parallel_draws(delta, Kpar, s, E0, kernel, window=None):
    """reference list (key, p if the photon is in the East-entering arm [lower], p if in the South-entering arm
    [upper]) - the lower arm plays the reference's 'U' (enters the splitter travelling straight on)."""
    y0 = 3
    xm = Kpar + delta + 5
    t0, t1 = window if window is not None else (0, Kpar - 1)
    out = []
    for t in range(t0, t1 + 1):
        up = (xm - Kpar + t, y0 + delta)
        lo = (xm - Kpar - delta + t, y0)
        pu = {(up[0] + dx, up[1] + dy): s*E0*g for (dx, dy), g in kernel.items()}
        pl = {(lo[0] + dx, lo[1] + dy): s*E0*g for (dx, dy), g in kernel.items()}
        for c in sorted(set(pu) | set(pl)):
            out.append(((t, c, E), pl.get(c, 0.0), pu.get(c, 0.0)))
    return out


# ------------------------------------------------------------------ bosons: two photons in a two-arm interferometer
ARM_CELLS = [(3, 1), (4, 1), (2, 2), (2, 3)]


def two_photon_world(phi, s=0.2, E0=1.0, burn=True):
    """Two photons meet on the first splitter (one from the West, one from the South), run through the two arms
    (phase phi per photon in the North-going arm), and meet again.  Burns recorded in the four arm cells."""
    w = PhotonBurnWorld(8, 6, 7, burn_s=s if burn else 0.0, burn_cells=ARM_CELLS)
    w.energetic('photon', E0)
    w.source(0, ['photon', 'photon'], {((1, 1, E, H_), (2, 0, N, H_)): 1.0})
    w.put((2, 1), BeamSplitter(0.5, '/'))
    w.put((2, 2), PhaseShifter(phi))
    w.put((2, 3), Mirror('/'))
    w.put((4, 1), Mirror('/'))
    w.put((4, 3), BeamSplitter(0.5, '/'))
    w.detector((5, 3), 'P:DE')
    w.detector((4, 4), 'P:DN')
    return w, rec_counts


def two_photon_draws(s, E0):
    return [((1, (3, 1), E), 0, s*E0), ((1, (2, 2), N), 1, s*E0), ((2, (4, 1), N), 0, s*E0), ((2, (2, 3), E), 1, s*E0)]


def rec_counts(eng, rng):
    n = {'DE': 0, 'DN': 0}
    for (_t, name, o, _q) in eng.events:
        n[name.split(':')[1]] += len(o) if isinstance(o, tuple) else int(o)
    return (photon_hits(eng, kicks=False), n['DE'], n['DN'])
