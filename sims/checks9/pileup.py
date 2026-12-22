# tiny check: two time-bins of Alice's photon (entangled with Bob's polarisation) pile up in a non-ticking cell
import os
import sys, math
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_edge2/itemE')); sys.path.insert(0,'../sim_quantum')
from frozen_engine import FrozenEngine
from engine import Engine, enumerate_runs, World, E, W
import setups
from setups import analyser, R, rec_sides, H_, V_, SQ2
from functools import partial
def world(frozen, b):
    w = World(30,14,60)
    w.source(0,['photon','photon'],{((12,6,W,H_),(13,6,E,H_)):SQ2, ((11,6,W,H_),(13,6,E,V_)):SQ2})
    analyser(w,(13+4,6),E,R(-b),'B')
    if frozen: w.frozen = frozen
    return w, partial(rec_sides, sides=('B',))
for name, fr in (('no slow cell',None),('cell (9,6) not ticking t=1..6, then released',[({(9,6)},1,7)]),('cell (9,6) skips ONE tick (t=2)',[({(9,6)},2,3)])):
    for b in (0.0, math.pi/4):
        w, rec = world(fr,b)
        for rule in ('checkin','post'):
            d,_ = enumerate_runs((lambda ch: FrozenEngine(w,ch,rule=rule)) if fr else (lambda ch: Engine(w,ch)), rec)
            print(f"{name:48s} Bob angle {b:.3f} rule {rule:8s}: {dict((k,round(v,6)) for k,v in d.items())}")
