"""Item D: clock coupling to the record-fed tally (subclass of sim_burns.BurnEngine; nothing upstream is edited).

New coupling: a massive packet's phase advances at the clock rate set by the tally at its cell, and the tally is fed
only by the burn record.  Per tick, with this tick's record (hit or no hit at every burn site c'):
    mass estimate   mhat(c') = (hit - burn_b) / burn_s            (unbiased: E[hit] = b + s m)
    tally           Phi(c)   = - sum_c' mhat(c') w(|c - c'|),     w(r) = 1 / max(r, soft)
    phase           amplitude of a branch *= exp(+i g sum_packets m_i Phi-part), i.e. exp(-i m Phi dt / hbar)
feel_own = False leaves out, for each packet, the sites that hold a copy of that same packet in some branch.
The record is classical, so each mass gets a record-dependent local unitary: no entanglement can form.
Ablation direct=True: no record; every branch gets exp(+i g_direct m_a m_b / r_ab) (Newtonian phase between the two
packets' own positions, the coupling assumed by Bose et al.).
"""
import cmath
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'sim_burns'))
import _paths  # noqa: F401,E402
from engine import STAT  # noqa: E402
from burn_engine import BurnEngine, BurnWorld  # noqa: E402


class GravWorld(BurnWorld):
    def __init__(self, W, H, T, burn_b=0.0, burn_s=0.0, g=0.0, feel_own=True, soft=1.0, direct=0.0):
        super().__init__(W, H, T, burn_b, burn_s)
        self.g, self.feel_own, self.soft, self.direct = float(g), bool(feel_own), float(soft), float(direct)


class GravEngine(BurnEngine):
    def __init__(self, world, chooser, **kw):
        super().__init__(world, chooser, **kw)
        self.g = getattr(world, 'g', 0.0); self.feel_own = getattr(world, 'feel_own', True)
        self.soft = getattr(world, 'soft', 1.0); self.direct = getattr(world, 'direct', 0.0)

    def _w(self, c, c2):
        r = ((c[0] - c2[0])**2 + (c[1] - c2[1])**2)**0.5
        return 1.0/max(r, self.soft)

    def _burn_phase(self):
        n0 = len(self.burns)
        super()._burn_phase()
        if not self.g:
            return
        rec = self.burns[n0:]                                    # this tick's record: (tick, cell, hit)
        b, s = self.burn_b, self.burn_s
        mhat = {c: ((1.0 if h else 0.0) - b)/s for (_t, c, h) in rec}
        for q in self.qs.values():
            midx = self._massive_idx(q.pids)
            if not midx:
                continue
            own = {i: {(cfg[i][0], cfg[i][1]) for cfg in q.amps if cfg[i][2] <= STAT} for i, _m in midx}
            ph = {}
            for i, mi in midx:
                pid = q.pids[i]
                for c in own[i]:
                    tot = 0.0
                    for c2, mh in mhat.items():
                        if not self.feel_own and c2 in own[i]:
                            continue
                        tot += mh*self._w(c, c2)
                    ph[(pid, c)] = self.g*mi*tot             # = -g m Phi(c)
            self._post(q, ('gphase', tuple(sorted(ph.items()))))

    def _resolve(self):
        if self.direct:
            for q in self.qs.values():
                if len(self._massive_idx(q.pids)) >= 2:
                    self._post(q, ('gdirect',))
        super()._resolve()

    def _apply_entry(self, q, entry):
        if entry[0] == 'gphase':
            ph = dict(entry[1]); pids = q.pids
            new = {}
            for c, a in q.amps.items():
                tot = 0.0
                for i, l in enumerate(c):
                    if l[2] <= STAT:
                        tot += ph.get((pids[i], (l[0], l[1])), 0.0)
                new[c] = a*cmath.exp(1j*tot)
            q.amps = new
        elif entry[0] == 'gdirect':
            midx = self._massive_idx(q.pids)
            new = {}
            for c, a in q.amps.items():
                tot = 0.0
                for x in range(len(midx)):
                    for y in range(x + 1, len(midx)):
                        (i, mi), (k, mk) = midx[x], midx[y]
                        tot += mi*mk*self._w((c[i][0], c[i][1]), (c[k][0], c[k][1]))
                new[c] = a*cmath.exp(1j*self.direct*tot)
            q.amps = new
        else:
            super()._apply_entry(q, entry)
