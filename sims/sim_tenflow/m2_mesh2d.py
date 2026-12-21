"""M2 runs: packets across a dislocated sector of the 2D graded mesh.  Usage: m2_mesh2d.py <worker 0|1> [posthoc]
Each job writes results/m2_runs/<key>.json; m2_report.py assembles results/m2.txt.  Job list fixed in m_thresholds.py
(registered) or in POSTHOC below (added after the registered runs were seen; reported separately)."""
import json
import os
import sys
import time

import numpy as np

import m_mesh as M
import m_thresholds as TH

OUT = os.path.join(M.HERE, 'results', 'm2_runs')
os.makedirs(OUT, exist_ok=True)


def key(geo, c, q, th, arr, rule):
    return f"{geo}_c{c:g}_q{q:g}_th{th:g}_{arr}_{rule}"


def registered():
    jobs = []
    for q in TH.Q_MASSLESS:                                   # main table
        jobs.append(('GEO', 0.0, q, 0.0, 'golden', 'reflect'))
        jobs += [('GEO', TH.C_MAIN, q, 0.0, 'golden', r) for r in TH.RULES]
    for q in TH.Q_MASSIVE:
        jobs.append(('GEO', 0.0, q, TH.MASSIVE_TH, 'golden', 'reflect'))
        jobs += [('GEO', TH.C_MAIN, q, TH.MASSIVE_TH, 'golden', r) for r in TH.RULES]
    jobs += [('GEO', TH.C_MAIN, 0.4, 0.0, 'random', r) for r in ('reflect', 'T24')]
    jobs += [('GEO', TH.C_DILUTE, q, 0.0, 'golden', r) for q in (0.4, 0.2, 0.1) for r in ('reflect', 'T24')]
    jobs += [('GEO', 1.0/240, q, 0.0, 'wall', r) for q in (0.8, 0.4, 0.2) for r in ('reflect', 'T24')]      # one dislocation, mid-beam
    jobs += [('GEO2', 0.0, q, 0.0, 'golden', 'reflect') for q in (0.2, 0.1)]
    jobs += [('GEO2', TH.C_BIG, 0.1, 0.0, 'golden', r) for r in ('reflect', 'T24')] + [('GEO2', TH.C_BIG, 0.2, 0.0, 'golden', 'reflect')]
    return jobs


POSTHOC = []          # filled after the registered runs (see m2_posthoc.py)


def cost(j):
    geo, c, q, th, arr, rule = j
    v = 2.0 if th == 0 else {0.46: 1.5, 0.23: 0.9, 0.115: 0.5}.get(q, 1.0)
    return (8 if geo == 'GEO2' else 1)/v


def main(jobs, worker):
    jobs = sorted(jobs, key=cost, reverse=True)[worker::2]
    for j in jobs:
        geo, c, q, th, arr, rule = j
        fn = os.path.join(OUT, key(*j) + '.json')
        if os.path.exists(fn):
            continue
        t0 = time.time()
        keep = geo == 'GEO' and q == 0.4 and th == 0.0 and arr == 'golden' and c in (0.0, TH.C_MAIN)
        r = M.run(c, q, th, arr, rule, getattr(TH, geo), keep=keep)
        if keep:
            S = r.pop('_S')
            d = r.pop('_d')
            cx, cy = S.shape[0]//2, S.shape[1]//2
            np.savez_compressed(fn[:-5] + '.npz', S=S[cx - 120:cx + 121, cy - 120:cy + 121].astype(np.float32),
                                dq=np.array([2*np.pi/S.shape[0], 2*np.pi/S.shape[1]]), d=d[::2, ::2].astype(np.float32))
        r.update(geo=geo, runtime_s=time.time() - t0)
        with open(fn, 'w') as f:
            json.dump(r, f, indent=1, default=float)
        print(f"{key(*j)}: T {r['T']}, head {r['head']:+.5f}, in far {r['in_far']:.4f}, lobe {r['P_main']:.4f}, L_tr {r['L_tr']:.5f}, {r['runtime_s']:.0f} s", flush=True)


if __name__ == '__main__':
    w = int(sys.argv[1])
    if len(sys.argv) > 2:
        import m2_posthoc
        main(m2_posthoc.JOBS, w)
    else:
        main(registered(), w)
