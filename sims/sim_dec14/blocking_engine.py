"""Test 2: pure blocking on the board engine (subclass of sim_edge2's FrozenEngine; nothing upstream is edited).

A stopped cell (world.frozen window) does nothing.  What happens to a packet whose receiver is stopped:
  hop = 'config'   it waits in its own cell; a cell holding a waiting packet accepts nothing.  Decided separately
                   inside every configuration (branch) of the joint table.
  hop = 'amp'      as 'config', but the waiting flag belongs to the cell: a cell refuses if it holds a waiting packet
                   in ANY configuration of the current (conditioned) table of any open question.
  hop = 'reflect'  the packet turns round in its own cell (a stopped cell is a mirror); nothing waits.
Refusals are the least fixed point: a hop is refused if the receiver is stopped or holds a refused packet.  Packets
that are free to go move together, so a train moves as a train and a head-on pair swaps.
one_intake = True adds "takes them one at a time": at most one packet enters a cell per tick; of several senders the
first in `priority` (directions of travel) goes, the others wait.  Decided inside each configuration.

The stored rules 'queue' and 'merge' live in sim_edge4/item5/queue_engine.py and are used from there.
T flow is not represented in this engine, so it is exempt from blocking by construction.
norm_log: (tick, question id, norm^2 before any renormalisation).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
for _p in (os.path.join(BASE, 'sim_quantum'), os.path.join(BASE, 'sim_edge2', 'itemE'), os.path.join(BASE, 'sim_edge4', 'item5')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from engine import Engine, STAT, LOST, DXY, E, N, W, S  # noqa: E402
from frozen_engine import FrozenEngine  # noqa: E402


class BlockingEngine(FrozenEngine):
    def __init__(self, world, chooser, hop='config', one_intake=False, priority=(E, N, W, S), **kw):
        super().__init__(world, chooser, rule='post', **kw)
        assert hop in ('config', 'amp', 'reflect')
        assert not (one_intake and hop != 'config'), 'the intake limit is implemented per configuration'
        self.hop = hop
        self.one_intake = one_intake
        self.priority = tuple(priority)
        self.norm_log = []
        self.n_refused = 0

    # ------------------------------------------------------------------ who is refused this tick
    def _plans(self, t, rel):
        """(qid, cfg) -> list of (index, cell, target, direction) for packets that try to hop this tick"""
        plans = {}
        for q in self.qs.values():
            for cfg in q.amps:
                ms = []
                for i, (x, y, d, _p) in enumerate(cfg):
                    if d == STAT and (x, y) in rel:
                        d = rel[(x, y)]
                    if d < STAT and not self.is_frozen((x, y), t):
                        ms.append((i, (x, y), (x + DXY[d][0], y + DXY[d][1]), d))
                if self.one_intake:
                    assert len({(m[1], m[3]) for m in ms}) == len(ms), 'intake limit: two identical packets in one mode'
                plans[(q.qid, cfg)] = ms
        return plans

    def _refusals(self, t, plans):
        refused = {key: set() for key in plans}
        if self.hop == 'reflect':
            for key, ms in plans.items():
                refused[key] = {i for (i, _c, tgt, _d) in ms if self.is_frozen(tgt, t)}
            return refused
        cell_flags = set()                                  # 'amp': cells holding a refused packet in any configuration

        def sweep():
            changed = False
            for key, ms in plans.items():
                ref = refused[key]
                wait = cell_flags if self.hop == 'amp' else {c for (i, c, _t, _d) in ms if i in ref}
                for (i, c, tgt, _d) in ms:
                    if i not in ref and (self.is_frozen(tgt, t) or tgt in wait):
                        ref.add(i)
                        wait.add(c)
                        changed = True
            return changed

        while True:
            while sweep():
                pass
            if not self.one_intake:
                break
            again = False
            for key, ms in plans.items():
                ref = refused[key]
                by_target = {}
                for m in ms:
                    if m[0] not in ref:
                        by_target.setdefault(m[2], []).append(m)
                for group in by_target.values():
                    if len(group) > 1:
                        group.sort(key=lambda m: self.priority.index(m[3]))
                        ref.update(m[0] for m in group[1:])
                        again = True
            if not again:
                break
        return refused

    # ------------------------------------------------------------------ movement
    def _move(self, t):
        if not self.frozen and not self.one_intake:
            return Engine._move(self, t)
        rel = self.w.releases.get(t, {})
        refused = self._refusals(t, self._plans(t, rel))
        Wd, Hd = self.w.W, self.w.H
        for q in self.qs.values():
            new = {}
            for cfg, a in q.amps.items():
                ref = refused[(q.qid, cfg)]
                self.n_refused += len(ref)
                nc = []
                for i, (x, y, d, p) in enumerate(cfg):
                    if d > STAT or self.is_frozen((x, y), t):
                        nc.append((x, y, d, p))             # terminal record, or the cell does not tick
                        continue
                    if d == STAT and (x, y) in rel:
                        d = rel[(x, y)]
                    if d < STAT:
                        if i in ref:
                            if self.hop == 'reflect':
                                d = (d + 2) % 4
                        else:
                            x += DXY[d][0]
                            y += DXY[d][1]
                            if not (0 <= x < Wd and 0 <= y < Hd):
                                p += 2*d + 16*(t + 1)       # edge record keeps direction and tick (as the fixed engine)
                                d = LOST
                    nc.append((x, y, d, p))
                nc = tuple(sorted(nc)) if q.boson else tuple(nc)
                new[nc] = new.get(nc, 0) + a
            q.amps = new

    def _housekeeping(self):
        for q in self.qs.values():
            self.norm_log.append((self.t, q.qid, self._norm2(q.amps)))
        super()._housekeeping()
