"""Direct test of the sim_quantum edge-record fix.  Usage: check_edge_fix.py before|after
'before' imports the saved pre-fix engine (prefix_copy/engine.py), 'after' the engine now in sim_quantum.
World of sim_edge4/item5/run_shared.py: one photon in two successive time bins leaving through the West edge."""
import json
import math
import os
import sys
from functools import partial

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
which = sys.argv[1]
sys.path.insert(0, os.path.join(BASE, 'sim_quantum'))
if which == 'before':
    sys.path.insert(0, os.path.join(HERE, 'prefix_copy'))
import engine                                                   # noqa: E402
from engine import Engine, World, enumerate_runs, ScriptChooser, E, W, STAT, LOST   # noqa: E402
from setups import analyser, R, rec_sides, H_, V_, SQ2          # noqa: E402

out = dict(engine_file=engine.__file__)


class Logged(Engine):
    def _housekeeping(self):
        self.norm_log = getattr(self, 'norm_log', [])
        for q in self.qs.values():
            self.norm_log.append(self._norm2(q.amps))
        super()._housekeeping()


for sign, nm in ((1, 'in phase'), (-1, 'antiphase')):
    w = World(30, 14, 60)
    w.source(0, ['photon'], {((12, 6, W, H_),): SQ2, ((11, 6, W, H_),): sign*SQ2})
    e = Logged(w, ScriptChooser([]), gc=False).run()
    labels = sorted({l for q in e.qs.values() for c in q.amps for l in c})
    out[f'one photon, two time bins, {nm}: norm^2 after both left'] = e.norm_log[-1]
    out[f'one photon, two time bins, {nm}: terminal labels'] = [list(l) for l in labels]
ps = []
for b in (0.0, math.pi/8, math.pi/4):
    w = World(30, 14, 60)
    w.source(0, ['photon', 'photon'], {((12, 6, W, H_), (13, 6, E, H_)): SQ2, ((11, 6, W, H_), (13, 6, E, V_)): SQ2})
    analyser(w, (26, 6), E, R(-b), 'B')
    d, _ = enumerate_runs(lambda ch: Engine(w, ch), partial(rec_sides, sides=('B',)))
    ps.append(d.get(('+',), 0.0))
out["Bell pair, Bob analyses after Alice's two bins left by the West edge: P(+) at 0, 22.5, 45 deg"] = ps
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, 'results', f'edge_fix_{which}.json'), 'w'), indent=1)
