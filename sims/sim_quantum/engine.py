"""Quantum-board engine: 2D lattice, packets, questions, non-local board.

Design under test (revised plan):
  * A *question* owns a sparse joint state vector: dict  config -> complex amplitude, where a
    config is a tuple with one *label* per particle in the question.  A label is
    (x, y, d, p): cell, direction (E,N,W,S, STAT = stationary) and a 2-valued internal index p
    (polarisation H/V for photons, |0>/|1> for an environment marker).
  * A *packet* (copy) is a distinct (particle, live label) that occurs in some branch.
    Packets carry nothing but a pointer to the question and their label.
  * Merge rule (strict): amplitudes add only when the whole config matches (dict key).
  * Detectors are explicit absorbing cells that measure the photon number at that cell.
    Resolution projects only that observable; everything else stays coherent.
  * Resolutions post an entry on the board; every copy of that question reads the board
    atomically at the start of the next tick (before moving / interacting / resolving).
    A resolver acting later in the same tick conditions on entries already posted
    (oververse global order = the order of `World.order`).
  * Packets of two questions that meet at an interaction cell merge the questions
    (tensor product of their tables).

Ablations (switches on Engine): resolver = 'literal' | 'noboard' | 'stale',
merge = 'loose', packet_scalars, marker_resolves.  Extension: bosonic (symmetrised
labels).  Utilities: factorise (split separable particles), gc (close dormant questions).

The engine never imports reference.py; the reference never imports this file.
"""
import math
import cmath
from collections import defaultdict

E, N, W, S, STAT, LOST, DETD, TAG = range(8)
DXY = ((1, 0), (0, 1), (-1, 0), (0, -1))
REFL = {'/': (N, E, S, W), '\\': (S, W, N, E)}
DIRNAME = 'ENWS'


# ----------------------------------------------------------------------------- elements
class BeamSplitter:
    """Transmit (amplitude t, same direction) or reflect (amplitude i r, mirror-like turn)."""
    kind = 'single'

    def __init__(self, T=0.5, orient='/'):
        self.t = math.sqrt(T)
        self.r = math.sqrt(1.0 - T)
        self.refl = REFL[orient]

    def act(self, lab):
        x, y, d, p = lab
        if d >= STAT:
            return ((lab, 1.0),)
        out = []
        if self.t > 0:
            out.append(((x, y, d, p), self.t))
        if self.r > 0:
            out.append(((x, y, self.refl[d], p), 1j * self.r))
        return out


class Mirror:
    kind = 'single'

    def __init__(self, orient='/'):
        self.refl = REFL[orient]

    def act(self, lab):
        x, y, d, p = lab
        if d >= STAT:
            return ((lab, 1.0),)
        return (((x, y, self.refl[d], p), 1.0),)


class PhaseShifter:
    kind = 'single'

    def __init__(self, phi):
        self.f = cmath.exp(1j * phi)

    def act(self, lab):
        if lab[2] >= STAT:
            return ((lab, 1.0),)
        return ((lab, self.f),)


class PolUnitary:
    """2x2 unitary on the internal index of a moving packet. U[out][in]."""
    kind = 'single'

    def __init__(self, U):
        self.U = [[complex(U[0][0]), complex(U[0][1])], [complex(U[1][0]), complex(U[1][1])]]

    def act(self, lab):
        x, y, d, p = lab
        if d >= STAT:
            return ((lab, 1.0),)
        out = []
        for q in (0, 1):
            c = self.U[q][p]
            if c != 0:
                out.append(((x, y, d, q), c))
        return out


def rotator(theta):
    """|H> -> cos th |H> + sin th |V>."""
    c, s = math.cos(theta), math.sin(theta)
    return PolUnitary([[c, -s], [s, c]])


class PBS:
    """Polarising beam splitter: H (p=0) transmits, V (p=1) reflects (amplitude 1)."""
    kind = 'single'

    def __init__(self, orient='/'):
        self.refl = REFL[orient]

    def act(self, lab):
        x, y, d, p = lab
        if d >= STAT:
            return ((lab, 1.0),)
        if p == 0:
            return ((lab, 1.0),)
        return (((x, y, self.refl[d], p), 1.0),)


class MarkerCoupler:
    """Interaction cell holding a stationary environment packet (marker).  Each moving packet
    in the cell rotates the marker's internal state by chi:
        |0> -> cos chi |0> + sin chi |1>,   |1> -> -sin chi |0> + cos chi |1>.
    Overlap of the marker states with/without a passage = cos chi."""
    kind = 'pair'

    def __init__(self, chi):
        self.chi = chi
        self.c = math.cos(chi)
        self.s = math.sin(chi)

    def act_group(self, labs):
        movers = [i for i, l in enumerate(labs) if l[2] < STAT]
        stats = [i for i, l in enumerate(labs) if l[2] == STAT]
        terms = [(list(labs), 1.0)]
        c, s = self.c, self.s
        for _m in movers:
            for st in stats:
                new = []
                for ls, a in terms:
                    x, y, d, p = ls[st]
                    outs = ((0, c), (1, s)) if p == 0 else ((0, -s), (1, c))
                    for q, cf in outs:
                        if abs(cf) < 1e-15:
                            continue
                        l2 = list(ls)
                        l2[st] = (x, y, d, q)
                        new.append((l2, a * cf))
                terms = new
        return terms


class CNOTCell:
    """Two moving packets in the same cell on the same tick: the one travelling in direction
    ctrl_dir controls a NOT on the other's internal index."""
    kind = 'pair'

    def __init__(self, ctrl_dir):
        self.cd = ctrl_dir

    def act_group(self, labs):
        movers = [i for i, l in enumerate(labs) if l[2] < STAT]
        if len(movers) != 2:
            return [(list(labs), 1.0)]
        a, b = movers
        if labs[a][2] != self.cd:
            a, b = b, a
        if labs[a][2] != self.cd:
            return [(list(labs), 1.0)]
        ls = list(labs)
        if ls[a][3] == 1:
            x, y, d, p = ls[b]
            ls[b] = (x, y, d, 1 - p)
        return [(ls, 1.0)]


# ----------------------------------------------------------------------------- world
class World:
    """Static description of an experiment.  Lattice edges are absorbing: a packet that
    leaves the grid becomes a terminal LOST label (recorded by the environment, never
    detected, never resolved)."""

    def __init__(self, W, H, T):
        self.W, self.H, self.T = W, H, T
        self.elements = {}      # cell -> single-particle element
        self.interactions = {}  # cell -> pair element (merges questions)
        self.detectors = {}     # cell -> name
        self.order = []         # oververse resolution order (cells)
        self.sources = []       # (tick, kinds, terms{config: amp})
        self.releases = defaultdict(dict)  # tick -> {cell: dir}
        self.markers = []       # cells holding a marker (created at tick 0)

    def put(self, cell, el):
        assert cell not in self.elements and cell not in self.detectors and cell not in self.interactions, cell
        if el.kind == 'pair':
            self.interactions[cell] = el
        else:
            self.elements[cell] = el

    def detector(self, cell, name):
        assert cell not in self.elements and cell not in self.detectors, cell
        self.detectors[cell] = name
        self.order.append(cell)

    def source(self, tick, kinds, terms):
        self.sources.append((tick, list(kinds), dict(terms)))

    def marker(self, cell, chi, state=0):
        self.put(cell, MarkerCoupler(chi))
        self.markers.append(cell)
        self.source(0, ['marker'], {((cell[0], cell[1], STAT, state),): 1.0})

    def release(self, tick, cell, d):
        self.releases[tick][cell] = d


# ----------------------------------------------------------------------------- choosers
class SampleChooser:
    def __init__(self, rng):
        self.rng = rng

    def choose(self, probs):
        r = self.rng.random()
        acc = 0.0
        last = 0
        for i, p in enumerate(probs):
            if p > 0:
                last = i
                acc += p
                if r < acc:
                    return i
        return last


class ScriptChooser:
    """Deterministic chooser for exact enumeration of every resolution outcome."""

    def __init__(self, script):
        self.script = script
        self.pos = 0
        self.trace = []

    def choose(self, probs):
        nz = [i for i, p in enumerate(probs) if p > 0]
        k = self.script[self.pos] if self.pos < len(self.script) else 0
        self.pos += 1
        self.trace.append((len(nz), probs[nz[k]], k))
        return nz[k]


def enumerate_runs(make_engine, record_fn):
    """Exact outcome distribution of the engine: depth-first over all resolution choices.
    Each leaf's probability is the product of the engine's own conditional probabilities."""
    dist = defaultdict(float)
    script = []
    leaves = 0
    while True:
        ch = ScriptChooser(script)
        eng = make_engine(ch)
        eng.run()
        p = 1.0
        for _, pr, _ in ch.trace:
            p *= pr
        dist[record_fn(eng)] += p
        leaves += 1
        full = [k for _, _, k in ch.trace]
        i = len(full) - 1
        while i >= 0 and full[i] + 1 >= ch.trace[i][0]:
            i -= 1
        if i < 0:
            break
        script = full[:i] + [full[i] + 1]
    return dict(dist), leaves


# ----------------------------------------------------------------------------- engine
class Question:
    __slots__ = ('qid', 'pids', 'amps', 'born', 'pending', 'boson', 'first_post', 'ndet')

    def __init__(self, qid, pids, amps, born, boson=False):
        self.qid = qid
        self.pids = pids
        self.amps = amps
        self.born = born
        self.pending = []
        self.boson = boson
        self.first_post = None
        self.ndet = 0


_SQF = [math.sqrt(math.factorial(n)) for n in range(12)]


def _fock_norm(cfg):
    """sqrt(prod n_m!) over repeated labels of a sorted config."""
    f = 1.0
    run = 1
    for i in range(1, len(cfg)):
        if cfg[i] == cfg[i - 1]:
            run += 1
        else:
            if run > 1:
                f *= _SQF[run]
            run = 1
    if run > 1:
        f *= _SQF[run]
    return f


class Engine:
    def __init__(self, world, chooser, resolver='proper', merge='strict', packet_scalars=False,
                 marker_resolves=False, bosonic=False, factorise=False, gc=True, prune=1e-12,
                 order=None, metrics=False):
        assert resolver in ('proper', 'literal', 'noboard', 'stale')
        assert merge in ('strict', 'loose')
        self.w = world
        self.ch = chooser
        self.resolver = resolver
        self.merge = merge
        self.packet_scalars = packet_scalars
        self.marker_resolves = marker_resolves
        self.bosonic = bosonic
        self.factorise = factorise
        self.gc = gc
        self.prune2 = prune * prune
        self.order = list(order) if order is not None else list(world.order)
        if marker_resolves:
            self.order = list(world.markers) + self.order
        self.metrics_on = metrics
        self.qs = {}
        self.next_qid = 0
        self.next_pid = 0
        self.kind = {}            # pid -> 'photon' | 'marker' | 'tag'
        self.source_pids = []     # per source: list of pids
        self.events = []          # (tick, detector name, outcome, qid)
        self.inconsistent = 0
        self.closed = []          # (qid, born, closed_tick, reason)
        self.t = 0
        # metrics
        self.m_ticks = []
        self.board_reads = 0
        self.copy_ticks = 0
        self.peak_board = 0
        self.wipe_latency = []
        self.n_merges = 0
        self.peak_amps = 0
        self.peak_packets = 0

    # ---------------------------------------------------------------- helpers
    def _new_q(self, pids, amps, boson=False):
        q = Question(self.next_qid, pids, amps, self.t, boson)
        self.qs[self.next_qid] = q
        self.next_qid += 1
        return q

    def _close(self, q, reason):
        self.closed.append((q.qid, q.born, self.t, reason))
        del self.qs[q.qid]

    @staticmethod
    def _norm2(amps):
        return sum((a.real * a.real + a.imag * a.imag) for a in amps.values())

    def _renorm(self, amps):
        n2 = self._norm2(amps)
        if n2 <= 0:
            return 0.0
        f = 1.0 / math.sqrt(n2)
        for k in amps:
            amps[k] *= f
        return n2

    # ---------------------------------------------------------------- tick
    def run(self):
        last_src = max([s[0] for s in self.w.sources] + [0])
        last_rel = max(list(self.w.releases.keys()) + [0])
        for t in range(self.w.T):
            self.t = t
            self._read_phase()
            self._emit(t)
            if not self.qs and t > last_src and t > last_rel:
                break
            self._move(t)
            self._merge_questions()
            self._interact()
            self._resolve()
            self._housekeeping()
        return self

    # 1. board read (atomic, before anything else)
    def _read_phase(self):
        live_total = 0
        for q in list(self.qs.values()):
            if self.metrics_on:
                live_total += self._n_packets(q)
            if not q.pending:
                continue
            for entry in q.pending:
                self._apply_entry(q, entry)
            self.wipe_latency.append(self.t - q.first_post)
            q.pending = []
            q.first_post = None
            n2 = self._renorm(q.amps)
            if n2 <= 0 or not q.amps:
                self.inconsistent += 1
                self._close(q, 'inconsistent')
                continue
            if not self._has_live(q) and (self.gc or not q.pids):
                self._close(q, 'resolved' if q.ndet else 'dormant')
        self.board_reads += live_total

    def _emit(self, t):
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
            amps = {}
            if self.packet_scalars and len(terms) > 1:
                # per-packet scalars: the copies only share a classical branch label; terms
                # with different labels can never add (no joint amplitude table).
                tag = self.next_pid
                self.next_pid += 1
                self.kind[tag] = 'tag'
                for i, (cfg, a) in enumerate(terms.items()):
                    amps[tuple(cfg) + ((-9, -9, TAG, i),)] = complex(a)
                pids = pids + [tag]
            elif self.bosonic:
                for cfg, a in terms.items():
                    sc = tuple(sorted(cfg))
                    amps[sc] = amps.get(sc, 0) + complex(a) * _fock_norm(sc)
            else:
                for cfg, a in terms.items():
                    amps[tuple(cfg)] = complex(a)
            self._renorm(amps)
            self._new_q(pids, amps, boson=self.bosonic and all(kd == 'photon' for kd in kinds))

    # 2. move (one cell per tick; edges absorb)
    def _move(self, t):
        rel = self.w.releases.get(t, {})
        Wd, Hd = self.w.W, self.w.H
        for q in self.qs.values():
            new = {}
            for cfg, a in q.amps.items():
                nc = []
                for (x, y, d, p) in cfg:
                    if d == STAT and (x, y) in rel:
                        d = rel[(x, y)]
                    if d < STAT:
                        dx, dy = DXY[d]
                        x += dx
                        y += dy
                        if not (0 <= x < Wd and 0 <= y < Hd):
                            # The terminal record keeps the copy's direction and tick (same stamp as
                            # sim_edge4's QueueEngine).  Without it two time bins of one particle leaving
                            # through one edge cell shared a label and their amplitudes added: not an
                            # isometry (found in sim_edge4 item 5, fixed here in sim_edge5).  p % 2 is unchanged.
                            p += 2 * d + 16 * (t + 1)
                            d = LOST
                    nc.append((x, y, d, p))
                nc = tuple(sorted(nc)) if q.boson else tuple(nc)
                new[nc] = new.get(nc, 0) + a
            q.amps = new

    # 3. merge questions whose packets share an interaction cell (or, bosonic, any cell)
    def _merge_questions(self):
        icells = self.w.interactions
        owner = {}
        parent = {}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for q in self.qs.values():
            parent[q.qid] = q.qid
        if self.marker_resolves:
            icells = {}
        for q in self.qs.values():
            cells = set()
            for cfg in q.amps:
                for l in cfg:
                    if l[2] <= STAT and ((l[0], l[1]) in icells or (q.boson and l[2] < STAT)):
                        cells.add((l[0], l[1]))
            for c in cells:
                if c in owner:
                    ra, rb = find(owner[c]), find(q.qid)
                    if ra != rb:
                        parent[rb] = ra
                else:
                    owner[c] = q.qid
        groups = defaultdict(list)
        for qid in parent:
            groups[find(qid)].append(qid)
        for root, members in groups.items():
            if len(members) < 2:
                continue
            members.sort()
            base = self.qs[members[0]]
            for m in members[1:]:
                other = self.qs.pop(m)
                self.n_merges += 1
                amps = {}
                if base.boson and other.boson:
                    for c1, a1 in base.amps.items():
                        for c2, a2 in other.amps.items():
                            c = tuple(sorted(c1 + c2))
                            f = _fock_norm(c) / (_fock_norm(c1) * _fock_norm(c2))
                            amps[c] = amps.get(c, 0) + a1 * a2 * f
                    self._renorm(amps)  # symmetrisation of a product state
                else:
                    assert not (base.boson or other.boson), 'mixed boson/non-boson merge unsupported'
                    for c1, a1 in base.amps.items():
                        for c2, a2 in other.amps.items():
                            amps[c1 + c2] = a1 * a2
                base.amps = amps
                base.pids = base.pids + other.pids
                base.born = min(base.born, other.born)

    # 4. local interactions in each cell
    def _interact(self):
        els = self.w.elements
        ics = {} if self.marker_resolves else self.w.interactions
        for q in self.qs.values():
            new = defaultdict(complex)
            touched = False
            for cfg, a in q.amps.items():
                hit = False
                for l in cfg:
                    if l[2] <= STAT and ((l[0], l[1]) in els or (l[0], l[1]) in ics):
                        hit = True
                        break
                if not hit:
                    new[cfg] += a
                    continue
                touched = True
                terms = [(list(cfg), a)]
                # pair interactions first (all packets in that cell in this branch)
                done_cells = set()
                for i, l in enumerate(cfg):
                    c = (l[0], l[1])
                    if l[2] <= STAT and c in ics and c not in done_cells:
                        done_cells.add(c)
                        idx = [j for j, m in enumerate(cfg) if m[2] <= STAT and (m[0], m[1]) == c]
                        el = ics[c]
                        nt = []
                        for ls, aa in terms:
                            for newlabs, cf in el.act_group([ls[j] for j in idx]):
                                l2 = list(ls)
                                for j, nl in zip(idx, newlabs):
                                    l2[j] = nl
                                nt.append((l2, aa * cf))
                        terms = nt
                for i, l in enumerate(cfg):
                    if l[2] < STAT and (l[0], l[1]) in els:
                        el = els[(l[0], l[1])]
                        nt = []
                        for ls, aa in terms:
                            for nl, cf in el.act(ls[i]):
                                l2 = list(ls)
                                l2[i] = nl
                                nt.append((l2, aa * cf))
                        terms = nt
                if q.boson:
                    f_in = _fock_norm(cfg)
                    for ls, aa in terms:
                        sc = tuple(sorted(ls))
                        new[sc] += aa * _fock_norm(sc) / f_in
                else:
                    for ls, aa in terms:
                        new[tuple(ls)] += aa
            if touched or self.merge == 'loose':
                amps = {k: v for k, v in new.items() if (v.real * v.real + v.imag * v.imag) > self.prune2}
                if self.merge == 'loose' and len(q.pids) > 1:
                    amps = self._loose_merge(q, amps)
                q.amps = amps

    def _loose_merge(self, q, amps):
        """Ablation: copies of a moving particle with identical (cell, dir, pol) merge even when
        the other packets' labels differ; the merged branch keeps the other labels of the
        larger-amplitude branch ("branch structure simplified")."""
        changed = False
        for k in range(len(q.pids)):
            if self.kind[q.pids[k]] != 'photon':
                continue
            groups = defaultdict(list)
            for cfg in amps:
                l = cfg[k]
                if l[2] < STAT:
                    groups[l].append(cfg)
            for lab, cfgs in groups.items():
                if len(cfgs) < 2:
                    continue
                cfgs.sort(key=lambda c: (-abs(amps[c]), c))
                keep = cfgs[0]
                tot = sum(amps[c] for c in cfgs)
                for c in cfgs[1:]:
                    del amps[c]
                amps[keep] = tot
                changed = True
        if changed:
            amps = {k: v for k, v in amps.items() if abs(v) ** 2 > self.prune2}
            self._renorm(amps)
        return amps

    # 5. resolutions, in the global (oververse) order
    def _outcome_fn(self, q, cell):
        x0, y0 = cell
        if q.boson:
            def f(cfg):
                n = 0
                for l in cfg:
                    if l[0] == x0 and l[1] == y0 and l[2] <= STAT:
                        n += 1
                return n
        else:
            pids = q.pids

            def f(cfg):
                return tuple(pids[i] for i, l in enumerate(cfg)
                             if l[0] == x0 and l[1] == y0 and l[2] <= STAT)
        return f

    def _apply_entry(self, q, entry):
        kind = entry[0]
        if kind == 'det':
            _, cell, outcome = entry
            f = self._outcome_fn(q, cell)
            keep = {c: a for c, a in q.amps.items() if f(c) == outcome}
            self._remove_at(q, keep, cell, outcome)
        elif kind == 'branch':
            _, cell, cfg = entry
            if cfg not in q.amps:
                q.amps = {}
                return
            f = self._outcome_fn(q, cell)
            outcome = f(cfg)
            self._remove_at(q, {cfg: 1.0}, cell, outcome)
        elif kind == 'weak':
            _, cell, hit, s = entry
            x0, y0 = cell
            new = {}
            for c, a in q.amps.items():
                here = any(l[0] == x0 and l[1] == y0 and l[2] < STAT for l in c)
                if hit:
                    if here:
                        new[c] = a * math.sqrt(s)
                else:
                    new[c] = a * (math.sqrt(1 - s) if here else 1.0)
            q.amps = new

    def _remove_at(self, q, keep, cell, outcome):
        """Absorb the packets at a detector cell.  Their full labels (incl. unmeasured
        polarisation) are kept as terminal records so branches that differ only in what the
        detector did not measure can never add (= tracing the absorbed packet out).  A record
        identical in every surviving branch carries no information and is dropped.
        (Bug found by the reference: deleting the label outright gave spurious interference.)"""
        x0, y0 = cell
        new = {}
        for c, a in keep.items():
            nc = tuple((l[0], l[1], DETD, l[3]) if (l[0] == x0 and l[1] == y0 and l[2] <= STAT) else l
                       for l in c)
            if q.boson:
                nc = tuple(sorted(nc))
            new[nc] = new.get(nc, 0) + a
        q.amps = new
        if outcome:
            q.ndet += 1
        if q.boson or not outcome or not new:
            return
        idx = [i for i, p in enumerate(q.pids) if p in outcome]
        drop = set(i for i in idx if len({c[i] for c in new}) == 1)
        if drop:
            q.amps = {tuple(l for i, l in enumerate(c) if i not in drop): a for c, a in new.items()}
            q.pids = [p for i, p in enumerate(q.pids) if i not in drop]

    def _conditioned(self, q):
        """Copy of q's table conditioned on entries already posted (same tick)."""
        if not q.pending or self.resolver == 'stale':
            return q.amps, q.pids
        saved = (q.amps, q.pids)
        q.amps = dict(q.amps)
        q.pids = list(q.pids)
        for e in q.pending:
            self._apply_entry(q, e)
        out = (q.amps, q.pids)
        q.amps, q.pids = saved
        return out

    def _post(self, q, entry):
        if q.first_post is None:
            q.first_post = self.t
        q.pending.append(entry)

    def _resolve(self):
        # which questions have a live packet at each resolving cell
        order = self.order
        oset = set(order)
        at = defaultdict(set)
        for q in self.qs.values():
            for cfg in q.amps:
                for l in cfg:
                    if l[2] <= STAT and (l[0], l[1]) in oset:
                        at[(l[0], l[1])].add(q.qid)
        if not at:
            return
        for cell in order:
            if cell not in at:
                continue
            for qid in sorted(at[cell]):
                q = self.qs.get(qid)
                if q is None:
                    continue
                if self.marker_resolves and cell in self.w.interactions:
                    self._resolve_marker(q, cell)
                elif self.resolver == 'noboard':
                    self._resolve_noboard(q, cell)
                elif self.resolver == 'literal':
                    self._resolve_literal(q, cell)
                else:
                    self._resolve_proper(q, cell)
        npend = sum(len(q.pending) for q in self.qs.values())
        self.peak_board = max(self.peak_board, npend)

    def _resolve_proper(self, q, cell):
        amps, pids = self._conditioned(q)
        saved = q.pids
        q.pids = pids
        f = self._outcome_fn(q, cell)
        q.pids = saved
        w = defaultdict(float)
        for c, a in amps.items():
            w[f(c)] += a.real * a.real + a.imag * a.imag
        tot = sum(w.values())
        empty = () if not q.boson else 0
        if tot <= 0 or (len(w) == 1 and empty in w):
            return
        outs = sorted(w.keys())
        k = self.ch.choose([w[o] / tot for o in outs])
        o = outs[k]
        self._post(q, ('det', cell, o))
        if o:
            self.events.append((self.t, self.w.detectors[cell], o, q.qid))

    def _resolve_literal(self, q, cell):
        amps, pids = self._conditioned(q)
        saved = q.pids
        q.pids = pids
        f = self._outcome_fn(q, cell)
        q.pids = saved
        cfgs = sorted(amps.keys())
        if not any(f(c) for c in cfgs):
            return
        ws = [abs(amps[c]) ** 2 for c in cfgs]
        tot = sum(ws)
        k = self.ch.choose([x / tot for x in ws])
        c = cfgs[k]
        self._post(q, ('branch', cell, c))
        o = f(c)
        if o:
            self.events.append((self.t, self.w.detectors[cell], o, q.qid))

    def _resolve_noboard(self, q, cell):
        """Ablation: no board.  The detector sees only its local copies, uses their absolute
        weights, and nothing is broadcast; other copies keep going unconditioned."""
        f = self._outcome_fn(q, cell)
        w = defaultdict(float)
        for c, a in q.amps.items():
            o = f(c)
            if o:
                w[o] += abs(a) ** 2
        if not w:
            return
        outs = sorted(w.keys())
        probs = [w[o] for o in outs]
        rest = max(0.0, 1.0 - sum(probs))
        k = self.ch.choose(probs + [rest])
        x0, y0 = cell
        new = {}
        if k < len(outs):
            o = outs[k]
            self.events.append((self.t, self.w.detectors[cell], o, q.qid))
            for c, a in q.amps.items():
                oc = f(c)
                if not oc:
                    new[c] = a
                elif oc == o:
                    nc = tuple((l[0], l[1], DETD, l[3]) if (l[0] == x0 and l[1] == y0 and l[2] <= STAT) else l
                               for l in c)
                    new[nc] = new.get(nc, 0) + a
        else:
            for c, a in q.amps.items():
                if not f(c):
                    new[c] = a
        q.amps = new

    def _resolve_marker(self, q, cell):
        """Ablation (original plan's marker rule): the marker resolves which-path instead of
        entangling.  Implemented as the weakest possible such rule, a two-outcome POVM with
        hit probability s = sin^2(chi) for a copy in the marker cell; the marker keeps a
        classical record (|1> after a hit)."""
        if self.kind[q.pids[0]] == 'marker' and len(q.pids) == 1:
            return
        x0, y0 = cell
        amps, _ = self._conditioned(q)
        tot = 0.0
        here = 0.0
        for c, a in amps.items():
            w = abs(a) ** 2
            tot += w
            if any(l[0] == x0 and l[1] == y0 and l[2] < STAT for l in c):
                here += w
        if here <= 0:
            return
        s = self.w.interactions[cell].s ** 2
        ph = s * here / tot
        k = self.ch.choose([ph, 1 - ph])
        self._post(q, ('weak', cell, k == 0, s))
        if k == 0:
            for mq in self.qs.values():
                if len(mq.pids) == 1 and self.kind[mq.pids[0]] == 'marker':
                    (cfg,) = list(mq.amps.keys())
                    if (cfg[0][0], cfg[0][1]) == cell and cfg[0][2] == STAT:
                        mq.amps = {((x0, y0, STAT, 1),): 1.0}

    # 6. housekeeping: GC dormant questions, optional factorisation, metrics
    def _housekeeping(self):
        if self.gc:
            for q in list(self.qs.values()):
                if q.pending:
                    continue
                if not self._has_live(q):
                    self._close(q, 'resolved' if q.ndet else 'dormant')
        for q in self.qs.values():
            if not q.boson and len(q.pids) > 1:
                self._drop_constant_terminals(q)
        if self.factorise:
            self._factorise()
        tot_amps = 0
        tot_pk = 0
        max_amps = 0
        max_pk = 0
        for q in self.qs.values():
            na = len(q.amps)
            npk = self._n_packets(q) if self.metrics_on else 0
            tot_amps += na
            tot_pk += npk
            max_amps = max(max_amps, na)
            max_pk = max(max_pk, npk)
        self.copy_ticks += tot_pk
        self.peak_amps = max(self.peak_amps, max_amps)
        self.peak_packets = max(self.peak_packets, max_pk)
        if self.metrics_on:
            self.m_ticks.append(dict(t=self.t, open_q=len(self.qs), amps=tot_amps, packets=tot_pk,
                                     max_amps=max_amps, max_packets=max_pk,
                                     board=sum(len(q.pending) for q in self.qs.values())))

    def _drop_constant_terminals(self, q):
        """A terminal record (lost at edge / absorbed) identical in every branch is an exact
        product factor: drop it."""
        first = next(iter(q.amps))
        drop = []
        for i, l in enumerate(first):
            if l[2] > STAT and l[2] != TAG and all(c[i] == l for c in q.amps):
                drop.append(i)
        if drop and len(drop) < len(first):
            ds = set(drop)
            q.amps = {tuple(l for i, l in enumerate(c) if i not in ds): a for c, a in q.amps.items()}
            q.pids = [p for i, p in enumerate(q.pids) if i not in ds]

    @staticmethod
    def _has_live(q):
        for cfg in q.amps:
            for l in cfg:
                if l[2] <= STAT:
                    return True
        return False

    def _n_packets(self, q):
        s = set()
        for cfg in q.amps:
            for i, l in enumerate(cfg):
                if l[2] <= STAT:
                    s.add((i, l))
        return len(s)

    def _factorise(self):
        """Split off any particle whose state is a product with the rest (rank-1 test)."""
        import numpy as np
        for q in list(self.qs.values()):
            if q.boson or q.pending or len(q.pids) < 2:
                continue
            k = 0
            while k < len(q.pids) and len(q.pids) >= 2:
                rows = {}
                cols = {}
                for cfg in q.amps:
                    rows.setdefault(cfg[k], len(rows))
                    cols.setdefault(cfg[:k] + cfg[k + 1:], len(cols))
                if len(rows) == 1:
                    sep = True
                    M = None
                else:
                    M = np.zeros((len(rows), len(cols)), complex)
                    for cfg, a in q.amps.items():
                        M[rows[cfg[k]], cols[cfg[:k] + cfg[k + 1:]]] = a
                    sv = np.linalg.svd(M, compute_uv=False)
                    sep = len(sv) < 2 or sv[1] < 1e-10 * sv[0]
                if not sep:
                    k += 1
                    continue
                if M is None:
                    (lab,) = rows.keys()
                    single = {(lab,): 1.0}
                    rest = {}
                    for cfg, a in q.amps.items():
                        rc = cfg[:k] + cfg[k + 1:]
                        rest[rc] = rest.get(rc, 0) + a
                else:
                    U, sv, Vh = np.linalg.svd(M)
                    rl = list(rows.keys())
                    cl = list(cols.keys())
                    single = {(rl[i],): U[i, 0] for i in range(len(rl)) if abs(U[i, 0]) ** 2 > self.prune2}
                    rest = {cl[j]: sv[0] * Vh[0, j] for j in range(len(cl)) if abs(Vh[0, j]) ** 2 > self.prune2}
                self._renorm(rest)
                pid = q.pids[k]
                q.pids = q.pids[:k] + q.pids[k + 1:]
                q.amps = rest
                nq = self._new_q([pid], single)
                nq.born = q.born
