"""Photons burn T (Plan E, item 4).  Subclass of sim_burns.BurnEngine; neither sim_quantum nor sim_burns is edited.

Author's rule: a photon burns T on every hop, in proportion to its energy, and always hops on the next tick.
What the engine separates:
  * deterministic T cost (ledger): every live packet costs its energy (photon: E per hop; mass at rest: m per tick)
    in every branch alike.  It is the same number whatever the branch, so it carries no which-branch information,
    is not written to the record and has no back-action.  (Ablation source='meanshare' lets gravity read the
    |amplitude|^2-weighted cost of unsettled copies instead of a record.)
  * recorded informative burns: after movement and interaction, every site (cell c, direction class d) draws one
    Bernoulli burn with probability
        p(branch) = floor + burn_s * sum over moving packets with direction d of  E * g(cell of packet - c)
    g = blur kernel (weights sum to 1; a one-cell kernel is "no blur").  p << 1 per hop in the physical regimes.
    The hit/no-hit is posted on the board: amplitudes are multiplied by sqrt(p) or sqrt(1 - p) (Kraus update).
  * kick: a hit also draws a deflection (none / left / right with probabilities 1 - kick, kick/2, kick/2; the draw
    does not depend on the branch).  At the end of the tick every moving packet inside the kernel footprint of a
    kicked site is turned by the net number of quarter turns.  All draws of a tick refer to the configuration
    after movement and interaction; kicks act at the end of the tick.
  * the record feeds the tallies: a hit of direction class d (unit vector n) adds  (1, n, n n)/burn_s  to the
    scalar, link and shape tallies of its cell; a hit of a stationary mass adds (1, 0, 0)/burn_s.
Bosonic photons: the hit probability depends on occupation numbers only, so the update is diagonal in the engine's
  sorted-label (Fock) table and needs no particle index; a kick turns every photon in the footprint, i.e. it is a
  permutation of modes.  Two bosonic questions that share a site are merged with the engine's symmetrised product.
Limits (stated, not hidden): one energy per packet kind (inside a bosonic question all photons share it); a site
  shared by a bosonic and a non-bosonic question raises NotImplementedError; stationary masses keep the Plan D
  per-cell rule (no blur kernel).
With a world that registers no photon energy the engine is BurnEngine, draw for draw.
"""
import math
from collections import defaultdict

import _paths4  # noqa: F401
from engine import STAT, DXY, _fock_norm
from burn_engine import BurnEngine, BurnWorld

PLUS = {(0, 0): 0.6, (1, 0): 0.1, (-1, 0): 0.1, (0, 1): 0.1, (0, -1): 0.1}     # test blur kernel, R0 ~ one cell
POINT = {(0, 0): 1.0}


class TallyMeter:
    """Reads the pull on a test body at `at` from the tallies fed by the burn record, over a set of cells and a
    time window.  kind 'static': couples to T00 + Tkk (dust source 1, photon source 2).  kind 'photon' with travel
    direction nprime: couples to T00 - 2 n'.T0 + n'n':T (dust 1, photon (1 - n.n')^2: parallel 0, across 1,
    antiparallel 4).  Geometric weight: component along `axis` of (cell - at)/|cell - at|^3."""

    def __init__(self, name, at, cells, t0, t1, kind='static', nprime=None, axis=(0, 1)):
        self.name, self.at, self.t0, self.t1, self.kind, self.nprime = name, at, t0, t1, kind, nprime
        self.w = {}
        for c in cells:
            dx, dy = c[0] - at[0], c[1] - at[1]
            r3 = (dx*dx + dy*dy)**1.5
            self.w[c] = (dx*axis[0] + dy*axis[1])/r3
        self.cells = frozenset(self.w)

    def active(self, t):
        return self.t0 <= t <= self.t1

    def coupling(self, d):
        if d == STAT:
            return 1.0
        n = DXY[d]
        if self.kind == 'static':
            return 2.0
        return (1.0 - (n[0]*self.nprime[0] + n[1]*self.nprime[1]))**2


class PhotonBurnWorld(BurnWorld):
    def __init__(self, W, H, T, burn_b=0.0, burn_s=0.0, photon_floor=0.0, kernel=None, kick=0.0, burn_cells=None, burn_window=None):
        super().__init__(W, H, T, burn_b, burn_s)
        self.energy = {}
        self.photon_floor = float(photon_floor)
        self.kernel = dict(kernel) if kernel else dict(POINT)
        assert abs(sum(self.kernel.values()) - 1.0) < 1e-12, 'kernel weights must sum to 1'
        assert all(self.kernel.get((-dx, -dy)) == g for (dx, dy), g in self.kernel.items()), 'kernel must be symmetric'
        self.kick = float(kick)
        self.burn_cells = frozenset(burn_cells) if burn_cells is not None else None
        self.burn_window = burn_window
        self.tmeters = []

    def energetic(self, kind, energy):
        assert self.photon_floor + self.burn_s*energy*max(self.kernel.values()) <= 1.0, 'burn probability out of range'
        self.energy[kind] = float(energy)

    def tally_meter(self, *a, **kw):
        m = TallyMeter(*a, **kw)
        self.tmeters.append(m)
        return m


class PhotonBurnEngine(BurnEngine):
    def __init__(self, world, chooser, burn_update=True, source='burn', **kw):
        super().__init__(world, chooser, burn_update=burn_update, **kw)
        assert source in ('burn', 'meanshare', 'none')
        self.source = source
        self.energy = getattr(world, 'energy', {})
        self.kernel = getattr(world, 'kernel', POINT)
        self.kick = getattr(world, 'kick', 0.0)
        self.pfloor = getattr(world, 'photon_floor', 0.0)
        self.burn_cells = getattr(world, 'burn_cells', None)
        self.burn_window = getattr(world, 'burn_window', None)
        self.tmeters = list(getattr(world, 'tmeters', ()))
        self.pburns = []       # photon burn record: (tick, cell, direction class, hit, kick)
        self.ms = []           # mean-share ablation: (tick, {(cell, d): expected energy})
        self.cost = []         # deterministic T cost ledger: (tick, cost summed over live packets)
        self.n_pburn_draws = 0
        self._ph_on = bool(self.energy) and (self.burn_s > 0 or self.pfloor > 0)
        self._last_tick = -1

    # ------------------------------------------------------------------ helpers
    def _energies(self, q):
        """energy of the packet at each table position (None if it has none).  In a bosonic table the positions
        are not particle indices, but every packet there is a photon of the one registered photon energy."""
        en, kind = self.energy, self.kind
        return [en.get(kind[p]) for p in q.pids]

    def _p_site(self, cfg, ens, cell, d):
        p = self.pfloor
        s, ker = self.burn_s, self.kernel
        cx, cy = cell
        for l, e in zip(cfg, ens):
            if e and l[2] == d:
                g = ker.get((cx - l[0], cy - l[1]))
                if g:
                    p += s*e*g
        return p

    def _merge_photon_qs(self, qids):
        base = self.qs[qids[0]]
        for m in qids[1:]:
            other = self.qs.pop(m)
            self.n_merges += 1
            if base.boson and other.boson:
                amps = {}
                for c1, a1 in base.amps.items():
                    for c2, a2 in other.amps.items():
                        c = tuple(sorted(c1 + c2))
                        amps[c] = amps.get(c, 0) + a1*a2*_fock_norm(c)/(_fock_norm(c1)*_fock_norm(c2))
                base.amps = amps
                self._renorm(base.amps)
            elif not base.boson and not other.boson:
                base.amps = {c1 + c2: a1*a2 for c1, a1 in base.amps.items() for c2, a2 in other.amps.items()}
            else:
                raise NotImplementedError('a photon burn site shared by a bosonic and a non-bosonic question is not supported')
            base.pids = base.pids + other.pids
            base.born = min(base.born, other.born)
            base.ndet += other.ndet
            if other.pending:
                base.pending = base.pending + other.pending
                posts = [t for t in (base.first_post, other.first_post) if t is not None]
                base.first_post = min(posts)
        return base

    # ------------------------------------------------------------------ phases
    def run(self):
        """Empty sites still burn through the photon floor.  As in BurnEngine, keep that record going inside every
        tally meter until its window closes, or a meter could tell 'question closed' from 'question open'."""
        super().run()
        if self._ph_on and self.pfloor > 0 and self.tmeters and self.source == 'burn':
            last = min(self.w.T - 1, max(m.t1 for m in self.tmeters))
            for t in range(self._last_tick + 1, last + 1):
                self.t = t
                if self.burn_window is None or self.burn_window[0] <= t <= self.burn_window[1]:
                    self._photon_burn_phase()
        return self

    def _resolve(self):
        self._last_tick = self.t
        if self.energy or self.mass:
            self._ledger()
        if self._ph_on and (self.burn_window is None or self.burn_window[0] <= self.t <= self.burn_window[1]):
            if self.source == 'burn':
                self._photon_burn_phase()
            elif self.source == 'meanshare':
                self._meanshare_phase()
        super()._resolve()                    # BurnEngine: stationary masses, then the detectors

    def _ledger(self):
        tot = 0.0
        mass, kind = self.mass, self.kind
        for q in self.qs.values():
            ens = self._energies(q)
            ms = [mass.get(kind[p]) for p in q.pids]
            n2 = num = 0.0
            for c, a in q.amps.items():
                w = a.real*a.real + a.imag*a.imag
                n2 += w
                x = 0.0
                for l, e, m in zip(c, ens, ms):
                    if l[2] < STAT and e:
                        x += e                # a hop costs the photon's energy
                    elif l[2] <= STAT and m:
                        x += m                # matter: gamma m per tick (gamma = 1 on this board)
                num += w*x
            if n2 > 0:
                tot += num/n2
        self.cost.append((self.t, tot))

    def _meanshare_phase(self):
        acc = defaultdict(float)
        for q in self.qs.values():
            ens = self._energies(q)
            if not any(ens):
                continue
            n2 = self._norm2(q.amps)
            for c, a in q.amps.items():
                w = (a.real*a.real + a.imag*a.imag)/n2
                for l, e in zip(c, ens):
                    if e and l[2] < STAT:
                        acc[((l[0], l[1]), l[2])] += w*e
        self.ms.append((self.t, dict(acc)))

    def _photon_burn_phase(self):
        ker, bc = self.kernel, self.burn_cells
        sites = defaultdict(set)
        for q in self.qs.values():
            ens = self._energies(q)
            if not any(ens):
                continue
            for cfg in q.amps:
                for l, e in zip(cfg, ens):
                    if e and l[2] < STAT:
                        for (dx, dy) in ker:
                            c = (l[0] + dx, l[1] + dy)
                            if bc is None or c in bc:
                                sites[(c, l[2])].add(q.qid)
        if self.pfloor > 0:                    # empty sites burn only through the floor; draw them where a meter looks
            for mt in self.tmeters:
                if mt.active(self.t):
                    for c in mt.cells:
                        for d in range(4):
                            sites.setdefault((c, d), set())
        alias = {}
        rot = defaultdict(int)
        b = self.pfloor
        for (cell, d) in sorted(sites):
            qids = sorted({alias.get(i, i) for i in sites[(cell, d)]})
            q = None
            if len(qids) > 1:
                q = self._merge_photon_qs(qids)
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
                saved = q.pids
                q.pids = pids
                ens = self._energies(q)
                q.pids = saved
                num = tot = 0.0
                for c, a in amps.items():
                    w = a.real*a.real + a.imag*a.imag
                    tot += w
                    num += w*self._p_site(c, ens, cell, d)
                p = num/tot if tot > 0 else b
            assert p <= 1.0 + 1e-12, 'burn probability above 1'
            if p <= 0.0:
                hit = False
            elif p >= 1.0:
                hit = True
            else:
                hit = self.ch.choose([p, 1.0 - p]) == 0
                self.n_pburn_draws += 1
            kick = 0
            if hit and self.kick > 0 and self.burn_update:
                kick = (0, 1, -1)[self.ch.choose([1.0 - self.kick, 0.5*self.kick, 0.5*self.kick])]
            self.pburns.append((self.t, cell, d, hit, kick))
            if q is not None and self.burn_update:
                self._post(q, ('pburn', cell, d, hit))
            if kick:
                for (dx, dy) in ker:
                    rot[(cell[0] + dx, cell[1] + dy)] += kick
        turns = tuple(sorted((c, r % 4) for c, r in rot.items() if r % 4))
        if turns:
            for q in self.qs.values():
                if any(self._energies(q)):
                    self._post(q, ('pkick', turns))

    # ------------------------------------------------------------------ board entries
    def _apply_entry(self, q, entry):
        if entry[0] == 'pburn':
            _, cell, d, hit = entry
            ens = self._energies(q)
            new = {}
            for c, a in q.amps.items():
                p = self._p_site(c, ens, cell, d)
                f = p if hit else 1.0 - p
                if f > 0.0:
                    new[c] = a*math.sqrt(f)
            q.amps = new
        elif entry[0] == 'pkick':
            rot = dict(entry[1])
            ens = self._energies(q)
            new = {}
            for c, a in q.amps.items():
                nc = tuple((l[0], l[1], (l[2] + rot[(l[0], l[1])]) % 4, l[3])
                           if (e and l[2] < STAT and (l[0], l[1]) in rot) else l for l, e in zip(c, ens))
                if q.boson:
                    nc = tuple(sorted(nc))
                new[nc] = new.get(nc, 0) + a
            q.amps = new
        else:
            super()._apply_entry(q, entry)


# ---------------------------------------------------------------------- read-out
def photon_hits(eng, cells=None, kicks=True):
    """the photon burn record as a sorted tuple of hits (tick, cell, direction[, kick]), optionally inside `cells`"""
    out = []
    for (t, c, d, h, k) in eng.pburns:
        if h and (cells is None or c in cells):
            out.append((t, c, d, k) if kicks else (t, c, d))
    return tuple(sorted(out))


def tally_reading(eng, meter):
    """pull on the meter's test body, from the record (photon hits and stationary-mass hits), floors subtracted,
    in units where dust of unit mass sitting in a cell for one tick contributes its geometric weight."""
    s = eng.burn_s
    tot = 0.0
    for (t, c, d, h, k) in eng.pburns:
        if h and meter.active(t) and c in meter.w:
            tot += meter.coupling(d)*meter.w[c]/s
    for (t, c, h) in eng.burns:
        if h and meter.active(t) and c in meter.w:
            tot += meter.w[c]/s
    if eng.pfloor > 0:
        n = meter.t1 - meter.t0 + 1
        tot -= eng.pfloor*n*sum(meter.coupling(d)*w for w in meter.w.values() for d in range(4))/s
    if eng.burn_b > 0:
        n = meter.t1 - meter.t0 + 1
        tot -= eng.burn_b*n*sum(meter.w.values())/s
    return tot


def meanshare_reading(eng, meter):
    tot = 0.0
    for (t, acc) in eng.ms:
        if meter.active(t):
            for (c, d), e in acc.items():
                if c in meter.w:
                    tot += meter.coupling(d)*meter.w[c]*e
    return tot
