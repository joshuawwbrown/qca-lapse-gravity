"""Burn rule on the quantum board (Plan D): gravity follows the actual random T burns.

Rule under test
  * A packet kind registered with a mass (BurnWorld.massive) burns T; photons and markers have
    no entry and never burn (earlier rounds: "moving matter burns T, photons none").
  * Each tick, every cell that holds a live massive copy in some branch draws one Bernoulli
    burn.  In a branch where the cell holds total mass m the burn probability is
        p = burn_b + burn_s * m          (burn_b: occupancy-blind floor, burn_s: per unit mass)
    so seen from outside the rate is "energy x funding" (the |amplitude|^2 share).
  * The burn record  [(tick, cell, hit), ...]  is classical.  It is the ONLY thing a gravity
    meter can read (Meter below); nothing reads amplitudes.
  * Back-action: every draw (hit or no hit) posts a weak which-branch entry ('burn', cell, hit)
    on the question's board.  Reading it multiplies each branch amplitude by
        sqrt(p_branch)  (hit)   or   sqrt(1 - p_branch)  (no hit)
    and renormalises: the Kraus operators of an efficient measurement of the mass in the cell.
    Like every other board entry it is conditioned on at once by anything acting later in the
    same tick and read by all copies at the start of the next tick.

Tick order (only the marked line is new; sim_quantum/engine.py is not modified):
    read board -> emit -> move -> merge questions -> interact -> BURN -> resolve -> housekeeping

Ablation switch: burn_update=False draws the burns from the same funded share but posts
nothing (noise without the amplitude update).

Limits: massive packets must be non-bosonic (the engine's bosonic tables are label-sorted and
lose the particle index).  Two questions with massive copies in the same cell are merged first,
because a shared burn correlates them.
"""
import math
from collections import defaultdict

import _paths  # noqa: F401
from engine import Engine, World, STAT


class Meter:
    """A gravity meter: integrates the burn record over a footprint of cells and a time window.

    It cannot tell which cell burned: a burn in a cell at lattice distance r from the meter's
    target cell is weighted like the vertical Newtonian pull on a sensor a height h above the
    target, w(r) = h^3 / (r^2 + h^2)^(3/2)  (w = 1 at the target).  radius cuts the footprint.
    """

    def __init__(self, name, cell, t0, t1, radius=0, height=1.0):
        self.name, self.cell, self.t0, self.t1 = name, tuple(cell), t0, t1
        self.radius, self.height = radius, height
        self.weights = {}
        x0, y0 = self.cell
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                r2 = dx * dx + dy * dy
                if r2 <= radius * radius:
                    self.weights[(x0 + dx, y0 + dy)] = height ** 3 / (r2 + height * height) ** 1.5
        self.cells = frozenset(self.weights)
        self.n_ticks = t1 - t0 + 1

    def active(self, t):
        return self.t0 <= t <= self.t1


class BurnWorld(World):
    def __init__(self, W, H, T, burn_b=0.0, burn_s=0.0):
        super().__init__(W, H, T)
        self.burn_b = float(burn_b)
        self.burn_s = float(burn_s)
        self.mass = {}          # packet kind -> mass (kinds not listed are massless)
        self.meters = []

    def massive(self, kind, mass=1.0):
        assert 0.0 <= self.burn_b + self.burn_s * mass <= 1.0, 'burn probability out of range'
        self.mass[kind] = float(mass)

    def meter(self, name, cell, t0, t1, radius=0, height=1.0):
        m = Meter(name, cell, t0, t1, radius, height)
        self.meters.append(m)
        return m


class BurnEngine(Engine):
    """Engine + burn phase.  With a plain World (no masses, no meters) it is the unmodified
    engine: the burn phase is skipped and no random number is drawn."""

    def __init__(self, world, chooser, burn_update=True, **kw):
        super().__init__(world, chooser, **kw)
        self.burn_update = burn_update
        self.burn_b = getattr(world, 'burn_b', 0.0)
        self.burn_s = getattr(world, 'burn_s', 0.0)
        self.mass = getattr(world, 'mass', {})
        self.meters = list(getattr(world, 'meters', ()))
        self.burns = []        # the classical burn record: (tick, cell, hit)
        self.n_burn_draws = 0
        self._last_burn_tick = -1
        self._burn_on = (bool(self.mass) and (self.burn_b > 0 or self.burn_s > 0)) or \
                        (bool(self.meters) and self.burn_b > 0)

    # ------------------------------------------------------------------ helpers
    def _massive_idx(self, pids):
        mass, kind = self.mass, self.kind
        return [(i, mass[kind[p]]) for i, p in enumerate(pids) if kind[p] in mass]

    def _merge_burners(self, qids):
        """Tensor-product merge of non-bosonic questions that share a burning cell."""
        base = self.qs[qids[0]]
        for m in qids[1:]:
            other = self.qs.pop(m)
            assert not (base.boson or other.boson), 'massive packets must be non-bosonic'
            self.n_merges += 1
            base.amps = {c1 + c2: a1 * a2 for c1, a1 in base.amps.items()
                         for c2, a2 in other.amps.items()}
            base.pids = base.pids + other.pids
            base.born = min(base.born, other.born)
            base.ndet += other.ndet
            if other.pending:
                base.pending = base.pending + other.pending
                posts = [t for t in (base.first_post, other.first_post) if t is not None]
                base.first_post = min(posts)
        return base

    # ------------------------------------------------------------------ burn phase
    def run(self):
        """The base loop stops as soon as no question is open.  Empty cells still burn through
        the floor, so keep the record going until every meter window has closed; otherwise a
        meter could tell 'question closed' from 'question open' by the missing floor burns."""
        super().run()
        if self._burn_on and self.meters and self.burn_b > 0:
            last = min(self.w.T - 1, max(m.t1 for m in self.meters))
            for t in range(self._last_burn_tick + 1, last + 1):
                self.t = t
                self._burn_phase()
        return self

    def _resolve(self):
        if self._burn_on:
            self._burn_phase()
        super()._resolve()

    def _burn_phase(self):
        self._last_burn_tick = self.t
        occ = defaultdict(set)                       # cell -> questions with a massive copy there
        for q in self.qs.values():
            midx = self._massive_idx(q.pids)
            if not midx:
                continue
            assert not q.boson, 'massive packets must be non-bosonic'
            for cfg in q.amps:
                for i, _m in midx:
                    l = cfg[i]
                    if l[2] <= STAT:
                        occ[(l[0], l[1])].add(q.qid)
        cells = set(occ)
        if self.burn_b > 0:                           # empty cells burn only through the floor
            for mt in self.meters:
                if mt.active(self.t):
                    cells |= mt.cells
        b, s = self.burn_b, self.burn_s
        alias = {}
        for cell in sorted(cells):                    # oververse order for burns: cell order
            qids = sorted({alias.get(i, i) for i in occ.get(cell, ())})
            q = None
            if len(qids) > 1:
                q = self._merge_burners(qids)
                for i in qids[1:]:
                    alias[i] = q.qid
                for k, v in list(alias.items()):
                    if v in qids[1:]:
                        alias[k] = q.qid
            elif qids:
                q = self.qs[qids[0]]
            if q is None:
                p = b
            else:
                amps, pids = self._conditioned(q)     # includes burns posted earlier this tick
                midx = self._massive_idx(pids)
                x0, y0 = cell
                num = tot = 0.0
                for c, a in amps.items():
                    w = a.real * a.real + a.imag * a.imag
                    m = 0.0
                    for i, mi in midx:
                        l = c[i]
                        if l[0] == x0 and l[1] == y0 and l[2] <= STAT:
                            m += mi
                    tot += w
                    num += w * (b + s * m)
                p = num / tot if tot > 0 else b
            if p <= 0.0:
                hit = False
            elif p >= 1.0:
                hit = True
            else:
                hit = self.ch.choose([p, 1.0 - p]) == 0
                self.n_burn_draws += 1
            self.burns.append((self.t, cell, hit))
            if q is not None and self.burn_update:
                self._post(q, ('burn', cell, hit))

    # ------------------------------------------------------------------ board entry
    def _apply_entry(self, q, entry):
        if entry[0] != 'burn':
            return super()._apply_entry(q, entry)
        _, (x0, y0), hit = entry
        b, s = self.burn_b, self.burn_s
        midx = self._massive_idx(q.pids)
        new = {}
        for c, a in q.amps.items():
            m = 0.0
            for i, mi in midx:
                l = c[i]
                if l[0] == x0 and l[1] == y0 and l[2] <= STAT:
                    m += mi
            p = b + s * m
            f = p if hit else 1.0 - p
            if f > 0.0:
                new[c] = a * math.sqrt(f)
        q.amps = new


# ---------------------------------------------------------------------- meter read-out
def meter_hits(eng, meter):
    """The burns inside the meter's footprint and window: sorted tuple of (tick, cell).  Misses
    are implicit, so the key is the same whether a certain no-burn was drawn or skipped."""
    cells = meter.cells
    return tuple(sorted((t, c) for (t, c, h) in eng.burns if h and c in cells and meter.active(t)))


def meter_count(eng, meter):
    cells = meter.cells
    return sum(1 for (t, c, h) in eng.burns if h and c in cells and meter.active(t))


def meter_reading(eng, meter, rng=None, read_sigma=0.0, step=None):
    """Calibrated estimate of the mass at the target cell (1.0 = one unit mass sitting there for
    the whole window): weighted burn count, floor subtracted, divided by the per-unit-mass
    signal.  read_sigma adds Gaussian read noise (same units); step quantises (ADC)."""
    b, s = eng.burn_b, eng.burn_s
    w = meter.weights
    tot = 0.0
    for (t, c, h) in eng.burns:
        if h and c in w and meter.active(t):
            tot += w[c]
    base = b * meter.n_ticks * sum(w.values())
    val = (tot - base) / (s * meter.n_ticks) if (s > 0 and meter.n_ticks > 0) else tot
    if read_sigma and rng is not None:
        val += rng.gauss(0.0, read_sigma)
    if step:
        val = round(val / step) * step
    return val
