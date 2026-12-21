"""T4: Bell pair with a slow region built from rule A on Alice's side.  sim_quantum's Engine is used unmodified; the
only new thing is one element class (a coin on the direction of travel), defined here.

World (after checks9/pileup.py and sim_edge4/item5/run_shared.py): Alice's photon is in two successive time bins
(cells 12 and 11, moving West), entangled with Bob's polarisation.  Cells 9, 8, 7, 6 on Alice's line carry the
staggered coin  d -> cos(th) d + i sin(th) (-d),  th = (-1)^x chi,  cos chi = f_slow^2  (massless rule A; the engine's
move is the hop).  Bob analyses at 0, 22.5, 45 deg, 9 cells East of the source, after both of Alice's time bins have
entered the slow region.  The run has 15 ticks: Bob's photon is detected at tick 12; the part of Alice's photon that the slow region turns
back would reach Bob's nearer detector at tick 16 (first run, 18 ticks: it did, and gave 'multi' counts; that is
ordinary light arriving, not signalling, so the run is cut before it).
Zero shift is a theorem for a unitary on Alice's side; this is a code check of the rule as an engine element.
"""
import json
import math
import os
import sys
from functools import partial

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'sim_quantum'))
from engine import Engine, World, enumerate_runs, ScriptChooser, E, W, STAT  # noqa: E402
from setups import analyser, R, rec_sides, H_, V_, SQ2  # noqa: E402

import importlib.util  # noqa: E402
_sp = importlib.util.spec_from_file_location('c2_thresholds', os.path.join(HERE, 'thresholds.py'))   # sim_quantum has its own thresholds.py
TH = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(TH)

RES = os.path.join(HERE, 'results')
OUT, DATA = [], {}


def say(s=''):
    print(s, flush=True)
    OUT.append(s)


class DirCoin:
    """rule A in a cell, massless: keep the direction with amplitude cos th, reverse it with amplitude i sin th."""
    kind = 'single'

    def __init__(self, th):
        self.c, self.s = math.cos(th), math.sin(th)

    def act(self, lab):
        x, y, d, p = lab
        if d >= STAT:
            return ((lab, 1.0),)
        out = [((x, y, d, p), self.c)]
        if self.s != 0.0:
            out.append(((x, y, (d + 2) % 4, p), 1j*self.s))
        return out


SLOW = (9, 8, 7, 6)


def bell_world(f_slow, b, bx=22, T=15):
    w = World(30, 14, T)
    w.source(0, ['photon', 'photon'], {((12, 6, W, H_), (13, 6, E, H_)): SQ2, ((11, 6, W, H_), (13, 6, E, V_)): SQ2})
    analyser(w, (bx, 6), E, R(-b), 'B')
    if f_slow is not None:
        chi = math.acos(f_slow**2)
        for x in SLOW:
            w.put((x, 6), DirCoin(chi if x % 2 == 0 else -chi))
    return w, partial(rec_sides, sides=('B',))


def single_norm(f_slow, sign, T=15):
    """one photon in two time bins, no partner: norm^2 of the table at every tick (before any renormalising) and
    where the amplitude is at the end"""
    w = World(30, 14, T)
    w.source(0, ['photon'], {((12, 6, W, H_),): SQ2, ((11, 6, W, H_),): sign*SQ2})
    chi = math.acos(f_slow**2)
    for x in SLOW:
        w.put((x, 6), DirCoin(chi if x % 2 == 0 else -chi))
    e = Engine(w, ScriptChooser([]), gc=False)
    log = []
    orig = e._housekeeping

    def hk():
        for q in e.qs.values():
            log.append(e._norm2(q.amps))
        orig()
    e._housekeeping = hk
    e.run()
    back = 0.0
    for q in e.qs.values():
        for cfg, a in q.amps.items():
            (x, y, d, p), = cfg
            if d == E:
                back += abs(a)**2
    return log, back


def main():
    ok_all = True
    B = TH.BELL
    say("== T4 Bell pair, slow region of rule A on Alice's side (sim_quantum Engine, unmodified): Bob's P(+) ==")
    table = {}
    for fs in (None,) + tuple(B['f_slow']):
        row = []
        for deg in B['angles_deg']:
            w, rec = bell_world(fs, math.radians(deg))
            d, nruns = enumerate_runs(lambda ch: Engine(w, ch), rec)
            row.append((d.get(('+',), 0.0), d.get(('-',), 0.0), sum(d.values()), dict((','.join(k), v) for k, v in d.items())))
        table[fs] = row
        say(f"   {'no slow region' if fs is None else f'f_slow = {fs} (chi = {math.acos(fs**2):.4f})':28s} | P(+) at " + ', '.join(f'{a:g}' for a in B['angles_deg']) + ' deg: '
            + ', '.join(f'{r[0]:.12f}' for r in row) + ' | P(-): ' + ', '.join(f'{r[1]:.12f}' for r in row) + f" | outcomes seen: {sorted(set(k for r in row for k in r[3]))}")
    worst = max(abs(table[fs][i][0] - table[None][i][0]) for fs in B['f_slow'] for i in range(len(B['angles_deg'])))
    ok = worst <= TH.NOSIG_TOL
    ok_all &= ok
    say(f"   Bob's largest shift {worst:.1e} (needed <= {TH.NOSIG_TOL:.0e}): {'PASS' if ok else 'FAIL'}")
    DATA['bell'] = dict(table={str(k): [(r[0], r[1], r[2]) for r in v] for k, v in table.items()}, worst=worst, ok=bool(ok))
    say('\n== T4 one photon in two time bins through the slow region: norm^2 of the table, and the share turned back ==')
    DATA['single'] = {}
    for fs in B['f_slow']:
        for sign, nm in ((1, 'in phase'), (-1, 'antiphase')):
            log, back = single_norm(fs, sign)
            dev = max(abs(v - 1) for v in log)
            okn = dev <= TH.NORM_TOL
            ok_all &= okn
            say(f"   f_slow = {fs}, {nm:9s}: largest |norm^2 - 1| over {len(log)} ticks {dev:.1e} (needed <= {TH.NORM_TOL:.0e}): {'PASS' if okn else 'FAIL'}; share moving back East at the end {back:.4f}")
            DATA['single'][f'{fs} {nm}'] = dict(norm_dev=dev, back=back, ok=bool(okn))
    say("   (the share turned back is the reflection off the sharp edges of a 4-cell region: see the report)")
    DATA['pass'] = bool(ok_all)
    say(f"\nT4 overall: {'PASS' if ok_all else 'FAIL'}")
    json.dump(DATA, open(os.path.join(RES, 't4.json'), 'w'), indent=1)
    open(os.path.join(RES, 't4.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
