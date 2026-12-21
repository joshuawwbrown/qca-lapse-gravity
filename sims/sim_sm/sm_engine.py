"""Cell state machine in the amplitude basis: a small exact engine (1D line of cells, a few packets).

State = branches; a branch = (probability, joint amplitude table, classical cell registers).  The table maps a
configuration (one tuple per packet) to an amplitude.  A packet is (x, d, pol, tm):
    x cell, d direction (+1 East, -1 West, 0 parked), pol 0 = H, 1 = V, 2 = '+', 3 = '-' (2, 3 are detector records),
    tm = sleep timer carried in the label (used by timer = 'label' only).
Classical randomness (detector outcomes, burn records) splits a branch; everything else is a map on the table.
Nothing classical may depend on which configuration is "real": cell flags and registers are computed from the whole
conditioned table of the branch.  That is where the variants differ:
    timer = 'label'  per-copy timer in the label (the stored queue, rule 15)
    timer = 'occ'    as 'label', plus: a cell that holds, in ANY configuration, a packet that does not leave this
                     tick is in state B and refuses arrivals (they wait); least fixed point, trains move together
    timer = 'whole'  one timer register per sleep cell; an arrival restarts it; all contents leave on expiry
    coin  = {cell: th}  rule A staggered coin (no timer): d -> cos(th) d + i sin(th) (-d) in that cell, then hop
    one_intake       at most one packet enters a cell per tick, decided inside each configuration (HOM ablation)
    demand = None | 'expect_wait' | 'expect_reflect' | 'record' | 'record_noupdate'   at world.demand_cell
"""
import cmath
import math
from collections import defaultdict

H_, V_, PLUS, MINUS = 0, 1, 2, 3
SQ2 = 1/math.sqrt(2)


class World:
    def __init__(self, timer='label', sleep=None, coin=None, one_intake=False, priority=(+1, -1),
                 demand=None, demand_cell=None, stop_at=0.75, burn_s=0.5, measure=None):
        assert timer in ('label', 'occ', 'whole')
        self.timer, self.sleep, self.coin = timer, dict(sleep or {}), dict(coin or {})
        self.one_intake, self.priority = one_intake, tuple(priority)
        self.demand, self.demand_cell, self.stop_at, self.burn_s = demand, demand_cell, stop_at, burn_s
        self.measure = dict(measure or {})      # tick -> list of (packet index, angle, phase on V)

    def sleep_n(self, x, pol):
        n = self.sleep.get(x, 0)
        return n[pol] if isinstance(n, tuple) else n


class Branch:
    __slots__ = ('p', 'tab', 'reg', 'rec')

    def __init__(self, p, tab, reg=None, rec=()):
        self.p, self.tab, self.reg, self.rec = p, tab, dict(reg or {}), tuple(rec)


def norm2(tab):
    return sum(abs(a)**2 for a in tab.values())


def _add(tab, cfg, a):
    tab[cfg] = tab.get(cfg, 0) + a


def measure_pol(br, i, angle, phase=0.0):
    """projective analyser on packet i: '+' = cos(angle) H + sin(angle) V after a phase on V; only this packet is projected"""
    out = {PLUS: {}, MINUS: {}}
    c, s = math.cos(angle), math.sin(angle)
    for cfg, a in br.tab.items():
        x, d, pol, tm = cfg[i]
        assert pol in (H_, V_), 'packet already measured'
        if pol == V_:
            a = a*cmath.exp(1j*phase)
        for o, w in ((PLUS, c if pol == H_ else s), (MINUS, -s if pol == H_ else c)):
            if w != 0.0:
                _add(out[o], cfg[:i] + ((x, d, o, tm),) + cfg[i+1:], a*w)
    tot = norm2(br.tab)
    res = []
    for o, tab in out.items():
        pr = norm2(tab)/tot if tot > 0 else 0.0
        if pr > 1e-300:
            res.append(Branch(br.p*pr, tab, br.reg, br.rec + (('pol', i, '+' if o == PLUS else '-'),)))
    return res


def _apply_coin(tab, w):
    if not w.coin:
        return tab
    for i in range(len(next(iter(tab)))):
        new = {}
        for cfg, a in tab.items():
            x, d, pol, tm = cfg[i]
            th = w.coin.get(x)
            if th is None or d == 0:
                _add(new, cfg, a)
                continue
            c, s = math.cos(th), math.sin(th)
            if abs(c) > 1e-15:
                _add(new, cfg, a*c)
            if abs(s) > 1e-15:
                _add(new, cfg[:i] + ((x, -d, pol, tm),) + cfg[i+1:], a*1j*s)
        tab = new
    return tab


def _demand(br, w, t):
    """demand rules at w.demand_cell; returns list of (branch, set of (cfg, i) refused this tick, waive flag)"""
    S = w.demand_cell
    tab, tot = br.tab, norm2(br.tab)
    if w.demand in ('expect_wait', 'expect_reflect'):
        arriving = {(cfg, i) for cfg in tab for i, (x, d, pol, tm) in enumerate(cfg) if d != 0 and tm == 0 and x + d == S}
        draw = sum(abs(tab[cfg])**2 for cfg in {c for c, _ in arriving})/tot
        if draw > w.stop_at and not br.reg.get('credit'):
            if w.demand == 'expect_wait':
                b = Branch(br.p, tab, br.reg, br.rec)
                b.reg['credit'] = True                           # it has saved T for two ticks: the arrival is accepted next tick
                return [(b, arriving)]
            new = {}
            for cfg, a in tab.items():
                c2 = tuple((x, -d, pol, tm) if (cfg, i) in arriving else (x, d, pol, tm) for i, (x, d, pol, tm) in enumerate(cfg))
                _add(new, c2, a)
            return [(Branch(br.p, new, br.reg, br.rec + (('stop', t),)), set())]   # turned round in its own cell; it hops back this tick
        b = Branch(br.p, tab, br.reg, br.rec)
        b.reg['credit'] = False
        return [(b, set())]
    if w.demand in ('record', 'record_noupdate'):
        inside = {cfg for cfg in tab if any(x == S and d != 0 for (x, d, pol, tm) in cfg)}
        occ = sum(abs(tab[c])**2 for c in inside)/tot
        if occ < 1e-300:
            return [(br, set())]
        flip = lambda cfg: tuple((x, -d, pol, tm) if x == S else (x, d, pol, tm) for (x, d, pol, tm) in cfg)
        s = w.burn_s
        if w.demand == 'record':                                 # Kraus pair: hit sqrt(s) on occupied, miss sqrt(1 - s) on occupied, 1 elsewhere
            hit = {flip(c): tab[c]*math.sqrt(s) for c in inside}
            miss = {c: a*(math.sqrt(1 - s) if c in inside else 1.0) for c, a in tab.items()}
            res = []
            for tb, name in ((hit, 'hit'), (miss, 'miss')):
                pr = norm2(tb)/tot
                if pr > 1e-300:
                    res.append((Branch(br.p*pr, tb, br.reg, br.rec + ((name, t),)), set()))
            return res
        hit = {}
        for c, a in tab.items():
            _add(hit, flip(c) if c in inside else c, a)
        return [(Branch(br.p*s*occ, hit, br.reg, br.rec + (('hit', t),)), set()), (Branch(br.p*(1 - s*occ), dict(tab), br.reg, br.rec + (('miss', t),)), set())]
    return [(br, set())]


def _move(br, w, refused0):
    tab, reg = br.tab, dict(br.reg)
    refused = set(refused0)
    if w.timer == 'whole':
        leave_ok = {}
        occupied = {x for cfg in tab for (x, d, pol, tm) in cfg if d != 0 and x in w.sleep}
        for x in occupied:
            if reg.get(x, 0) > 0:
                reg[x] -= 1
                leave_ok[x] = False
            else:
                leave_ok[x] = True
        new, arrivals = {}, set()
        for cfg, a in tab.items():
            nc = []
            for (x, d, pol, tm) in cfg:
                if d != 0 and leave_ok.get(x, True):
                    x += d
                    if x in w.sleep:
                        arrivals.add(x)
                nc.append((x, d, pol, 0))
            _add(new, tuple(nc), a)
        for x in arrivals:                                       # interrupt: back to B with a new timer
            reg[x] = w.sleep_n(x, H_)
        return Branch(br.p, new, reg, br.rec)
    if w.timer == 'occ':
        holds = {x for cfg in tab for (x, d, pol, tm) in cfg if d != 0 and tm > 0}
        holds |= {cfg[i][0] for (cfg, i) in refused}
        changed = True
        while changed:
            changed = False
            for cfg in tab:
                for i, (x, d, pol, tm) in enumerate(cfg):
                    if d != 0 and tm == 0 and (cfg, i) not in refused and x + d in holds:
                        refused.add((cfg, i))
                        holds.add(x)
                        changed = True
    if w.one_intake:
        for cfg in tab:
            by_target = defaultdict(list)
            for i, (x, d, pol, tm) in enumerate(cfg):
                if d != 0 and tm == 0 and (cfg, i) not in refused:
                    by_target[x + d].append((w.priority.index(d), i))
            for group in by_target.values():
                for _pri, i in sorted(group)[1:]:
                    refused.add((cfg, i))
    new = {}
    for cfg, a in tab.items():
        nc = []
        for i, (x, d, pol, tm) in enumerate(cfg):
            if d == 0 or (cfg, i) in refused:
                pass
            elif tm > 0:
                tm -= 1
            else:
                x += d
                tm = w.sleep_n(x, pol if pol in (H_, V_) else H_)
            nc.append((x, d, pol, tm))
        _add(new, tuple(nc), a)
    return Branch(br.p, new, reg, br.rec)


def run(world, table, ticks):
    """exact evolution; returns the list of final branches (probabilities sum to 1 when every map is an isometry)"""
    branches = [Branch(1.0, dict(table))]
    for t in range(ticks):
        for (i, angle, phase) in world.measure.get(t, ()):
            branches = [b2 for b in branches for b2 in measure_pol(b, i, angle, phase)]
        nxt = []
        for b in branches:
            b = Branch(b.p, _apply_coin(b.tab, world), b.reg, b.rec)
            for b2, refused in (_demand(b, world, t) if world.demand else [(b, set())]):
                nxt.append(_move(b2, world, refused))
        branches = nxt
    for (i, angle, phase) in world.measure.get(ticks, ()):
        branches = [b2 for b in branches for b2 in measure_pol(b, i, angle, phase)]
    return branches


def marginal(branches, i, key=lambda pk: (pk[0], pk[1])):
    """distribution of key(packet i), summed over everything else (each branch renormalised: detector statistics)"""
    dist = defaultdict(float)
    for b in branches:
        tot = norm2(b.tab)
        if tot <= 0:
            continue
        for cfg, a in b.tab.items():
            dist[key(cfg[i])] += b.p*abs(a)**2/tot
    return dict(dist)


def tv(d1, d2):
    return 0.5*sum(abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in set(d1) | set(d2))


def p_record(branches, i, sign='+'):
    return sum(b.p for b in branches if ('pol', i, sign) in b.rec)
