"""Shared finding of Plan G: what a cell does with arrivals while it is not ticking.

Subclass of sim_edge2's FrozenEngine (per-cell ticks); nothing upstream is edited.
  hop = 'merge'  the round-2 rule: a copy in a non-ticking cell waits, and a copy hopping in gets the same label.
                 Two orthogonal one-photon states (successive time bins) become one state: not an isometry.
  hop = 'queue'  candidate: the cell writes on each arrival how many of its own ticks the arrival must sit out,
                 namely the number of ticks the cell has missed so far.  The stamp is kept in the label
                 (internal index + 2 * ticks still to sit out), so labels never coincide: the map is a relabelling.
                 A cell that is L ticks behind holds up to L + 1 time bins, and stays L ticks behind for good.
                 The same rule is applied at the absorbing lattice edge: a lost copy's terminal record carries its
                 direction and tick.  (Found in this round: sim_quantum's edge record drops the tick, so two time bins
                 of one photon lost at one edge cell become one record - the same non-isometric merge.  With one-tick
                 packets, which is all earlier rounds used, the two engines give identical statistics.)
norm_log: (tick, question id, norm^2 before any renormalisation).
Limits: no optical element or detector may sit in a cell that ever misses a tick (the stamp shares the internal index).
"""
import _paths5  # noqa: F401
from engine import STAT, LOST, DXY
from frozen_engine import FrozenEngine


class QueueEngine(FrozenEngine):
    def __init__(self, world, chooser, hop='queue', rule='post', **kw):
        super().__init__(world, chooser, rule=rule, **kw)
        assert hop in ('merge', 'queue')
        self.hop = hop
        self.norm_log = []
        self._lag = {}
        if hop == 'queue':
            for cells, _t0, _t1 in self.frozen:
                for c in cells:
                    assert c not in world.elements and c not in world.detectors and c not in world.interactions, c

    def lag(self, cell, t):
        """ticks 0..t that the cell has missed"""
        key = (cell, t)
        if key not in self._lag:
            self._lag[key] = sum(1 for tau in range(t + 1) if self.is_frozen(cell, tau))
        return self._lag[key]

    def _move(self, t):
        if self.hop == 'merge':
            return super()._move(t)
        rel = self.w.releases.get(t, {})
        Wd, Hd = self.w.W, self.w.H
        for q in self.qs.values():
            assert not q.boson, 'queue rule: implemented for distinguishable packets'
            new = {}
            for cfg, a in q.amps.items():
                nc = []
                for (x, y, d, p) in cfg:
                    if d > STAT or self.is_frozen((x, y), t):
                        nc.append((x, y, d, p))                    # terminal record, or the cell does not tick
                        continue
                    if d == STAT and (x, y) in rel:
                        d = rel[(x, y)]
                    if d < STAT:
                        wait, p0 = p//2, p % 2
                        if wait > 0:
                            p = p0 + 2*(wait - 1)                  # one of the cell's own ticks sat out
                        else:
                            dx, dy = DXY[d]
                            x += dx
                            y += dy
                            if not (0 <= x < Wd and 0 <= y < Hd):
                                p = p0 + 2*d + 16*(t + 1)          # edge record keeps direction and tick
                                d = LOST
                            else:
                                p = p0 + 2*self.lag((x, y), t)
                    nc.append((x, y, d, p))
                nc = tuple(nc)
                new[nc] = new.get(nc, 0) + a
            q.amps = new

    def _housekeeping(self):
        for q in self.qs.values():
            self.norm_log.append((self.t, q.qid, self._norm2(q.amps)))
        super()._housekeeping()
