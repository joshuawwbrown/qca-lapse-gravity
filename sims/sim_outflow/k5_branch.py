"""K5: branch-U mismatch.  One packet splits; its branches take different routes and timings to the same cell.  If
the U they carry differs on arrival, the branches are distinguishable by their own register (and their clocks run at
different rates afterwards).  Three accumulation rules on the 3D flow lattice, steady and pulsing source.
Writes results/k5.txt, k5.json."""
import numpy as np

import k_flow as FL
import k_thresholds as TH
from k_common import Report

R = Report('k5')
say = R.say
P = TH.K5
N, c2 = P['N'], P['c2']
cx = N//2
A = (cx + 8, cx, cx)
n_after = P['steps'] - P['split']
mx, py, my = (0, -1), (1, +1), (1, -1)
pad = lambda mv: mv + [None]*(n_after - len(mv))
scripts = {'b1 (-x then +y)': pad([mx]*6 + [py]*6),
           'b2 (+y then -x)': pad([py]*6 + [mx]*6),
           'b3 (waits 28, then as b1)': [None]*28 + [mx]*6 + [py]*6,
           'b4 (b1 + detour 5 out, 5 back)': pad([mx]*6 + [py]*6 + [py]*5 + [my]*5)}
say(f"== K5 {N}^3 flow lattice, c^2 = {c2}, lump sink, split at step {P['split']} in A = centre + (8, 0, 0), all branches in B = centre + (2, 6, 0) at step {P['steps']} ==")
res = {}
for label, pulse in (('steady source', 0.0), ('pulsing source (+-50%)', P['pulse'])):
    U, pos, tally, j = FL.branch_run(N, c2, P['steps'], FL.lump(N, (cx, cx, cx)), A, scripts, P['split'], ramp=P['ramp'], pulse=pulse)
    assert all(tuple(pos[k]) == (cx + 2, cx + 6, cx) for k in scripts), 'a branch did not end in B'
    names = list(scripts)
    ref = abs(U[names[0]]['signed'])
    say(f"\n   {label}: U gained by b1 under the signed rule = {U[names[0]]['signed']:+.6e} (unit for the mismatches below)")
    for k in names:
        u = U[k]
        say(f"      {k:32s} signed + level {u['signed']:+.9e}   rectified + level {u['rect']:+.9e}   signed, no level {u['nolevel']:+.9e}   (level terms met {u['level_met']:+.3e}, against-flow hops {u['against']:.3e})")
    mis = {rule: max(abs(U[a][rule] - U[b][rule]) for a in names for b in names)/ref for rule in ('signed', 'rect', 'nolevel')}
    rect14 = (U[names[3]]['rect'] - U[names[0]]['rect'])/ref
    nl13 = (U[names[2]]['nolevel'] - U[names[0]]['nolevel'])/ref
    ident = abs((U[names[2]]['nolevel'] - U[names[0]]['nolevel']) + (U[names[2]]['level_met'] - U[names[0]]['level_met']))/ref
    res[label] = dict(U={k: U[k] for k in names}, mismatch=mis, rect_b4_b1=rect14, nolevel_b3_b1=nl13, nolevel_identity=ident, unit=ref)
    say(f"      largest mismatch / unit:  signed + level {mis['signed']:.1e};  rectified + level {mis['rect']:.4f};  signed without level {mis['nolevel']:.2e}")
    say(f"      signed + level (registered <= 1e-10): {R.check('K5 signed + level, ' + label, mis['signed'] <= TH.K5_SIGNED_MAX, 'mine')}")
    say(f"      rectified, b4 - b1 = {rect14:+.4f} (registered >= 0.5; hand estimate 2.1): {R.check('K5 rectified mismatch, ' + label, rect14 >= TH.K5_RECT_MIN, 'mine')}")
    if pulse:
        say(f"      no level term, b3 - b1 = {nl13:+.4f} (registered |.| >= 0.01): {R.check('K5 no-level mismatch, pulsing', abs(nl13) >= TH.K5_NOLEVEL_PULSE_MIN, 'mine')};  "
            f"it equals the level terms the branches missed to {ident:.1e} (registered <= 1e-10): {R.check('K5 no-level mismatch = missed level terms', ident <= TH.K5_NOLEVEL_IDENTITY, 'mine')}")
    else:
        say(f"      no level term, b3 - b1 = {nl13:+.2e} (steady flow: reported; it is the residual level deficit {max(abs(U[k]['level_met']) for k in names)/ref:.1e} of the unit)")
say("\n   -> only 'signed current on the link crossed + level term' gives every branch the same U in the same cell (it is then a function of the cell: the tally).")
say("      Outflow-only counting, or dropping the level term, makes U a record of the route: a per-copy label that differs between arms.")
say("      Stored consequence of such a label (sim_sm/results/t4.txt, not rerun): 'arm timers 3 and 4: visibility 0.000000000'.")
R.data['runs'] = res
R.close()
