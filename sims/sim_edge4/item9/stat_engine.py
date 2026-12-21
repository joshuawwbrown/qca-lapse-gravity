"""Item 9: statistics and caps on the quantum board (mixin over sim_quantum.Engine and its burn subclasses;
nothing upstream is edited).

What a cell stores.  In the engine's bosonic table a configuration is a sorted tuple of labels, i.e. a multiset:
exactly the occupation number of every mode (cell, direction, internal index), with no packet identity.  That is the
"occupation-number cell" of the plan; nothing limits the count per mode.

Switches (all off = the engine it is mixed into, call for call):
  stats = 'dist'   distinguishable packets (engine default)
          'bose'   the engine's bosonic table, extended to any kind listed in world.identical_kinds
          'fermi'  sorted labels with the sign of the sorting permutation; a configuration that would repeat a
                   label has amplitude zero.  Absorbed or lost fermions get their direction and tick written into the
                   terminal label, so records made at different times are different modes.
  cap    = None    no cap
          'delete' after the optics of each tick, amplitudes of configurations with two live packets in one mode are
                   deleted; the engine renormalises at the next resolution (cap_log keeps the surviving norm^2)
          'hold'   of the packets about to hop out of one mode, one hops, the others wait one tick.  A waiting packet
                   is flagged (internal index + 2) so that the cell's optics do not act on it again; the flag clears
                   when it hops.  No back-pressure: a later packet may enter the cell while one waits.
norm_log: (tick, question id, norm^2 before any renormalisation) after the optics of each tick.
"""
import math
from collections import defaultdict

import _paths9  # noqa: F401
from engine import Engine, STAT, LOST, DETD, DXY, _fock_norm
from photon_burn_engine import PhotonBurnEngine


class Tritter:
    """Three-port Fourier splitter.  A packet arriving with direction dirs[k] leaves with direction dirs[j] with
    amplitude U[j][k] = exp(2 pi i j k / 3)/sqrt(3)."""
    kind = 'single'

    def __init__(self, dirs):
        self.dirs = tuple(dirs)
        w = complex(math.cos(2*math.pi/3), math.sin(2*math.pi/3))
        self.U = [[w**((j*k) % 3)/math.sqrt(3) for k in range(3)] for j in range(3)]

    def act(self, lab):
        x, y, d, p = lab
        if d not in self.dirs:
            return ((lab, 1.0),)
        k = self.dirs.index(d)
        return [((x, y, self.dirs[j], p), self.U[j][k]) for j in range(3)]


def sort_sign(labels):
    """(sorted tuple, sign of the sorting permutation); sign 0 if a label repeats."""
    ls = list(labels)
    n = len(ls)
    sign = 1
    for i in range(n):
        for j in range(i + 1, n):
            if ls[i] == ls[j]:
                return tuple(sorted(ls)), 0
            if ls[i] > ls[j]:
                sign = -sign
    return tuple(sorted(ls)), sign


class StatMixin:
    def __init__(self, world, chooser, stats=None, cap=None, **kw):
        bosonic = kw.pop('bosonic', False)
        if stats is None:
            stats = 'bose' if bosonic else 'dist'
        assert stats in ('dist', 'bose', 'fermi') and cap in (None, 'delete', 'hold')
        super().__init__(world, chooser, bosonic=(stats == 'bose'), **kw)
        self.stats, self.cap = stats, cap
        self.identical = {'photon'} | set(getattr(world, 'identical_kinds', ()))
        self.fermi = set()            # ids of fermionic questions
        self.norm_log = []
        self.cap_log = []             # 'delete': (tick, qid, norm^2 before, norm^2 after)
        self._plain = (stats != 'fermi' and cap is None and self.identical == {'photon'})
        if not self._plain:
            assert not kw.get('packet_scalars') and kw.get('merge', 'strict') == 'strict' and not kw.get('marker_resolves')

    # ------------------------------------------------------------------ emission
    def _emit(self, t):
        if self._plain:
            return super()._emit(t)
        for k, (tick, kinds, terms) in enumerate(self.w.sources):
            if tick != t:
                continue
            pids = list(range(self.next_pid, self.next_pid + len(kinds)))
            self.next_pid += len(kinds)
            for p, kd in zip(pids, kinds):
                self.kind[p] = kd
            while len(self.source_pids) <= k:
                self.source_pids.append(None)
            self.source_pids[k] = pids
            ident = len(set(kinds)) == 1 and kinds[0] in self.identical
            amps = {}
            if ident and self.stats == 'bose':
                for cfg, a in terms.items():
                    sc = tuple(sorted(cfg))
                    amps[sc] = amps.get(sc, 0) + complex(a)*_fock_norm(sc)
            elif ident and self.stats == 'fermi':
                for cfg, a in terms.items():
                    sc, sg = sort_sign(cfg)
                    if sg:
                        amps[sc] = amps.get(sc, 0) + complex(a)*sg
            else:
                for cfg, a in terms.items():
                    amps[tuple(cfg)] = complex(a)
            self._renorm(amps)
            q = self._new_q(pids, amps, boson=ident and self.stats in ('bose', 'fermi'))
            if ident and self.stats == 'fermi':
                self.fermi.add(q.qid)

    # ------------------------------------------------------------------ movement
    def _move(self, t):
        if self.stats != 'fermi' and self.cap != 'hold':
            return super()._move(t)
        rel = self.w.releases.get(t, {})
        Wd, Hd = self.w.W, self.w.H
        hold = self.cap == 'hold'
        for q in self.qs.values():
            fermi = q.qid in self.fermi
            new = {}
            for cfg, a in q.amps.items():
                stay = set()
                if hold and q.boson and not fermi:
                    seen = set()
                    for i, l in enumerate(cfg):
                        if l[2] < STAT:
                            if l in seen:
                                stay.add(i)          # a packet of this mode already hops this tick
                            seen.add(l)
                nc = []
                for i, (x, y, d, p) in enumerate(cfg):
                    if i in stay:
                        nc.append((x, y, d, p % 2 + 2))
                        continue
                    if d == STAT and (x, y) in rel:
                        d = rel[(x, y)]
                    if d < STAT:
                        if hold:
                            p = p % 2
                        dx, dy = DXY[d]
                        x += dx
                        y += dy
                        if not (0 <= x < Wd and 0 <= y < Hd):
                            if fermi:
                                p = p + 2*d + 16*(t + 1)
                            d = LOST
                    nc.append((x, y, d, p))
                if fermi:
                    nc, sg = sort_sign(nc)
                    if sg:
                        new[nc] = new.get(nc, 0) + a*sg
                else:
                    nc = tuple(sorted(nc)) if q.boson else tuple(nc)
                    new[nc] = new.get(nc, 0) + a
            q.amps = new

    # ------------------------------------------------------------------ merging questions
    def _merge_questions(self):
        if not self.fermi:
            return super()._merge_questions()
        owner, parent = {}, {q.qid: q.qid for q in self.qs.values()}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        assert not self.w.interactions, 'fermi mode: pair elements are not supported'
        for q in self.qs.values():
            if q.qid not in self.fermi:
                continue
            for c in {(l[0], l[1]) for cfg in q.amps for l in cfg if l[2] < STAT}:
                if c in owner:
                    ra, rb = find(owner[c]), find(q.qid)
                    if ra != rb:
                        parent[rb] = ra
                else:
                    owner[c] = q.qid
        groups = defaultdict(list)
        for qid in parent:
            groups[find(qid)].append(qid)
        for members in groups.values():
            if len(members) < 2:
                continue
            members.sort()
            base = self.qs[members[0]]
            for m in members[1:]:
                other = self.qs.pop(m)
                self.fermi.discard(m)
                self.n_merges += 1
                amps = {}
                for c1, a1 in base.amps.items():
                    for c2, a2 in other.amps.items():
                        c, sg = sort_sign(c1 + c2)
                        if sg:
                            amps[c] = amps.get(c, 0) + a1*a2*sg
                base.amps = amps
                self._renorm(base.amps)            # antisymmetrised product of orthogonal one-particle states
                base.pids = base.pids + other.pids
                base.born = min(base.born, other.born)

    # ------------------------------------------------------------------ optics
    def _interact(self):
        if self.stats != 'fermi' and self.cap != 'hold':
            super()._interact()
        else:
            assert not self.w.interactions, 'fermi / hold modes: pair elements are not supported'
            els = self.w.elements
            for q in self.qs.values():
                fermi = q.qid in self.fermi
                new = defaultdict(complex)
                touched = False
                for cfg, a in q.amps.items():
                    idx = [i for i, l in enumerate(cfg) if l[2] < STAT and l[3] < 2 and (l[0], l[1]) in els]
                    if not idx:
                        new[cfg] += a
                        continue
                    touched = True
                    terms = [(list(cfg), a)]
                    for i in idx:
                        el = els[(cfg[i][0], cfg[i][1])]
                        nt = []
                        for ls, aa in terms:
                            for nl, cf in el.act(ls[i]):
                                l2 = list(ls)
                                l2[i] = nl
                                nt.append((l2, aa*cf))
                        terms = nt
                    if fermi:
                        for ls, aa in terms:
                            sc, sg = sort_sign(ls)
                            if sg:
                                new[sc] += aa*sg
                    elif q.boson:
                        f_in = _fock_norm(cfg)
                        for ls, aa in terms:
                            sc = tuple(sorted(ls))
                            new[sc] += aa*_fock_norm(sc)/f_in
                    else:
                        for ls, aa in terms:
                            new[tuple(ls)] += aa
                if touched:
                    q.amps = {k: v for k, v in new.items() if (v.real*v.real + v.imag*v.imag) > self.prune2}
        if self.cap == 'delete':
            for q in self.qs.values():
                if not q.boson or q.qid in self.fermi:
                    continue
                before = self._norm2(q.amps)
                keep = {}
                for cfg, a in q.amps.items():
                    live = [l for l in cfg if l[2] <= STAT]
                    if len(set(live)) == len(live):
                        keep[cfg] = a
                if len(keep) != len(q.amps):
                    q.amps = keep
                    after = self._norm2(keep)
                    self.cap_log.append((self.t, q.qid, before, after))
                    if after <= self.prune2:
                        q.amps = {}
                        self.inconsistent += 1
        for q in self.qs.values():
            self.norm_log.append((self.t, q.qid, self._norm2(q.amps)))

    # ------------------------------------------------------------------ absorption
    def _remove_at(self, q, keep, cell, outcome):
        if q.qid not in self.fermi:
            return super()._remove_at(q, keep, cell, outcome)
        x0, y0 = cell
        new = {}
        for c, a in keep.items():
            nc = [(l[0], l[1], DETD, l[3] + 2*l[2] + 16*(self.t + 1)) if (l[0] == x0 and l[1] == y0 and l[2] <= STAT) else l
                  for l in c]
            nc, sg = sort_sign(nc)
            if sg:
                new[nc] = new.get(nc, 0) + a*sg
        q.amps = new
        if outcome:
            q.ndet += 1


class StatEngine(StatMixin, Engine):
    pass


class BosonBurnEngine(StatMixin, PhotonBurnEngine):
    """Burns for identical massive bosons.  p = burn_b + burn_s * (mass in the cell) only needs how many packets of
    the kind sit in the cell, which the Fock table gives without a particle index.  world.mass_burn_cells (optional)
    limits the cells that draw.  The phase is BurnEngine._burn_phase with the two non-bosonic asserts removed and the
    symmetrised product used when two bosonic questions share a burning cell."""

    def __init__(self, world, chooser, **kw):
        super().__init__(world, chooser, **kw)
        bc = getattr(world, 'mass_burn_cells', None)
        self.mass_burn_cells = frozenset(bc) if bc is not None else None

    def _merge_burners(self, qids):
        if not any(self.qs[i].boson for i in qids):
            return super()._merge_burners(qids)
        return self._merge_photon_qs(qids)            # symmetrised product; raises on a mixed pair

    def _burn_phase(self):
        self._last_burn_tick = self.t
        occ = defaultdict(set)
        for q in self.qs.values():
            midx = self._massive_idx(q.pids)
            if not midx:
                continue
            for cfg in q.amps:
                for i, _m in midx:
                    l = cfg[i]
                    if l[2] <= STAT:
                        occ[(l[0], l[1])].add(q.qid)
        cells = set(occ)
        if self.burn_b > 0:
            for mt in self.meters:
                if mt.active(self.t):
                    cells |= mt.cells
        if self.mass_burn_cells is not None:
            cells &= self.mass_burn_cells
        b, s = self.burn_b, self.burn_s
        alias = {}
        for cell in sorted(cells):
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
                amps, pids = self._conditioned(q)
                midx = self._massive_idx(pids)
                x0, y0 = cell
                num = tot = 0.0
                for c, a in amps.items():
                    w = a.real*a.real + a.imag*a.imag
                    m = 0.0
                    for i, mi in midx:
                        l = c[i]
                        if l[0] == x0 and l[1] == y0 and l[2] <= STAT:
                            m += mi
                    tot += w
                    num += w*(b + s*m)
                p = num/tot if tot > 0 else b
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
