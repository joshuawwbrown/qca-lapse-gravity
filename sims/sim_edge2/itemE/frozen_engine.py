"""Item E: per-cell ticks and per-cell board reads (subclass of sim_quantum.Engine; nothing upstream is edited).

world.frozen = [(set of cells, t0, t1), ...]: those cells do not tick for t0 <= t < t1 (t1 = None: never again).
A copy in a cell that does not tick does not hop and does not read the board.  A copy can still hop INTO such a cell
(its own cell ticked).

Rules compared (what happens to board entries when some copy cannot read them):
  'checkin'  baseline of the design: the amplitude table is conditioned at posting (as in the engine), but an entry
             stays on the board until every copy that was live at posting has ticked and read it.
  'post'     rule (i): conditioned at posting and cleared at once.  A frozen copy whose branch was ruled out is a
             stale copy: it reads when its cell next ticks, before it does anything, and vanishes.
  'entry'    rule (ii): a copy that hops into a non-ticking cell is settled there and then.  Basis: the engine's
             label basis for that packet (cell, direction and internal index, i.e. H/V for a photon), with one more
             outcome "not in the core".  Settled copies need no board reads.
In this engine the amplitude table belongs to the question, not to the copies, so 'checkin' and 'post' give the same
statistics by construction; they differ in what stays on the board.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'sim_quantum'))
from engine import Engine, STAT, LOST, DXY  # noqa: E402


class FrozenEngine(Engine):
    def __init__(self, world, chooser, rule='post', **kw):
        super().__init__(world, chooser, **kw)
        assert rule in ('checkin', 'post', 'entry')
        self.rule = rule
        self.frozen = list(getattr(world, 'frozen', ()))
        self.board = []          # entries not yet read by everyone: [qid, tick posted, set of (pid, label) still to read]
        self.ghosts = set()      # stale copies sitting in non-ticking cells: (pid, label)
        self.settled = set()     # pids settled on entry (rule 'entry')
        self.log = []            # per tick: (t, entries on the board, open questions, stale copies, questions)
        self.n_settles = 0

    def is_frozen(self, cell, t):
        for cells, t0, t1 in self.frozen:
            if cell in cells and t >= t0 and (t1 is None or t < t1):
                return True
        return False

    # ------------------------------------------------------------------ copies
    def _copies(self, q, only_frozen_at=None):
        out = set()
        for cfg in q.amps:
            for i, l in enumerate(cfg):
                if l[2] <= STAT and (only_frozen_at is None or self.is_frozen((l[0], l[1]), only_frozen_at)):
                    out.add((q.pids[i], l))
        return out

    # ------------------------------------------------------------------ board
    def _post(self, q, entry):
        super()._post(q, entry)
        if self.rule == 'checkin':
            self.board.append([q.qid, self.t, self._copies(q)])
        elif self.rule == 'entry':
            self.board.append([q.qid, self.t, {c for c in self._copies(q) if c[0] not in self.settled}])

    def _read_phase(self):
        t = self.t
        if not self.frozen:
            return super()._read_phase()
        # copies whose cell ticks now read every entry addressed to them
        for rec in self.board:
            rec[2] = {c for c in rec[2] if self.is_frozen((c[1][0], c[1][1]), t)}
        self.board = [rec for rec in self.board if rec[2]]
        self.ghosts = {g for g in self.ghosts if self.is_frozen((g[1][0], g[1][1]), t)}
        before = {}
        for q in self.qs.values():
            if q.pending:
                before[q.qid] = self._copies(q, only_frozen_at=t)
        qs_before = dict(self.qs)
        super()._read_phase()                                   # statistics are fixed at posting, for every rule
        for qid, cb in before.items():
            q = self.qs.get(qid)
            now = self._copies(q, only_frozen_at=t) if q is not None else set()
            self.ghosts |= {c for c in (cb - now) if c[0] not in self.settled}
        del qs_before

    # ------------------------------------------------------------------ movement with per-cell ticks
    def _move(self, t):
        if not self.frozen:
            return super()._move(t)
        rel = self.w.releases.get(t, {})
        Wd, Hd = self.w.W, self.w.H
        entered = {}
        for q in self.qs.values():
            new = {}
            for cfg, a in q.amps.items():
                nc = []
                for i, (x, y, d, p) in enumerate(cfg):
                    if d <= STAT and self.is_frozen((x, y), t):
                        nc.append((x, y, d, p)); continue         # this cell does not tick
                    if d == STAT and (x, y) in rel:
                        d = rel[(x, y)]
                    if d < STAT:
                        dx, dy = DXY[d]
                        x += dx; y += dy
                        if not (0 <= x < Wd and 0 <= y < Hd):
                            d = LOST
                        elif self.is_frozen((x, y), t):
                            entered.setdefault(q.qid, set()).add(i)
                    nc.append((x, y, d, p))
                nc = tuple(sorted(nc)) if q.boson else tuple(nc)
                new[nc] = new.get(nc, 0) + a
            q.amps = new
        if self.rule == 'entry':
            for qid, idx in sorted(entered.items()):
                q = self.qs[qid]
                assert not q.boson, 'settling on entry is implemented for distinguishable packets'
                for i in sorted(idx):
                    self._settle(q, q.pids[i])

    def _settle(self, q, pid):
        amps, pids = self._conditioned(q)
        if pid not in pids:
            return
        i = pids.index(pid); t = self.t
        w = {}
        for c, a in amps.items():
            l = c[i]
            key = l if (l[2] <= STAT and self.is_frozen((l[0], l[1]), t)) else 'outside'
            w[key] = w.get(key, 0.0) + (a.real*a.real + a.imag*a.imag)
        tot = sum(w.values())
        outs = sorted(w.keys(), key=repr)
        if len(outs) > 1:
            k = self.ch.choose([w[o]/tot for o in outs]); o = outs[k]
        else:
            o = outs[0]
        self.n_settles += 1
        if o != 'outside':
            self.settled.add(pid)
        self._post(q, ('settle', pid, o, tuple(k for k in outs if k != 'outside')))

    def _apply_entry(self, q, entry):
        if entry[0] != 'settle':
            return super()._apply_entry(q, entry)
        _, pid, o, core = entry
        if pid not in q.pids:
            return
        i = q.pids.index(pid)
        if o == 'outside':
            core = set(core)
            q.amps = {c: a for c, a in q.amps.items() if c[i] not in core}
        else:
            q.amps = {c: a for c, a in q.amps.items() if c[i] == o}

    # ------------------------------------------------------------------ bookkeeping
    def _housekeeping(self):
        super()._housekeeping()
        if self.frozen:
            self.log.append((self.t, len(self.board), sum(1 for q in self.qs.values() if len(q.amps) > 1), len(self.ghosts), len(self.qs)))
