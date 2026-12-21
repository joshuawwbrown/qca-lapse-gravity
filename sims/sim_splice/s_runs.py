"""All registered wave runs.  Usage: s_runs.py <worker 0|1>.  Each job writes results/scan/<key>.json or results/sector/<key>.json
(skipped if present).  Job lists are fixed in s_prereg.py.
A third argument 'rev' runs the worker's list from its cheap end (used after worker 1 died, most likely of the memory limit, while both
workers analysed a q = 0.0125 scan at once; see results/run_notes.txt).  <file>.claim marks a job as taken."""
import json
import math
import os
import sys
import time

import s_lib as S
import s_prereg as PR

OUT_SCAN, OUT_SEC = os.path.join(S.HERE, 'results', 'scan'), os.path.join(S.HERE, 'results', 'sector')
GEO = dict(A=PR.GEOA, B=PR.GEOB, OLD=PR.GEO_OLD)


def scan_key(rule, q, th):
    return f"{rule}_q{q:g}_th{th:g}"


def sector_key(geo, c, q, th, rule):
    return f"{geo}_c{c:g}_q{q:g}_th{th:g}_{rule}"


def scan_cost(rule, q, th):
    lam = 2*math.pi/q
    L = 0 if rule == 'reflect' else int(rule.split('-')[-1]) if rule.startswith('S-') else 16
    NB = max(128, 2**math.ceil(math.log2(4*lam)), 2**math.ceil(math.log2(max(4*L, 1))))
    NY = 4*math.ceil(4*3.0/q)
    v = 2.0 if th == 0 else max(0.1, 2.0*q/math.hypot(q, 2*th))
    return NB*NY*(NY/2)/v/(1024*1920*480)*33.0                         # seconds, from sim_tenflow's 32 s at q = 0.025


def sector_cost(geo, c, q, th, rule):
    v = 2.0 if th == 0 else {0.46: 1.4, 0.23: 0.9}.get(q, 1.0)
    return (75.0 if geo == 'B' else 7.0)*2.0/v


def all_jobs():
    jobs = [('scan', j, scan_cost(*j)) for j in PR.scan_jobs()] + [('sector', j, sector_cost(*j)) for j in PR.sector_jobs()]
    jobs.sort(key=lambda t: -t[2])
    load, assign = [0.0, 0.0], [[], []]
    for kind, j, cst in jobs:
        w = 0 if load[0] <= load[1] else 1
        assign[w].append((kind, j))
        load[w] += cst
    return assign, load


if __name__ == '__main__':
    w = int(sys.argv[1])
    os.makedirs(OUT_SCAN, exist_ok=True)
    os.makedirs(OUT_SEC, exist_ok=True)
    assign, load = all_jobs()
    print(f'worker {w}: {len(assign[w])} jobs, estimated {load[w]/60:.1f} min', flush=True)
    todo = assign[w][::-1] if len(sys.argv) > 2 and sys.argv[2] == 'rev' else assign[w]      # 'rev': a helper process takes the same list from its cheap end
    for kind, j in todo:
        fn = os.path.join(OUT_SCAN, scan_key(*j) + '.json') if kind == 'scan' else os.path.join(OUT_SEC, sector_key(*j) + '.json')
        if os.path.exists(fn) or os.path.exists(fn + '.claim'):
            continue
        open(fn + '.claim', 'w').close()
        t0 = time.time()
        if kind == 'scan':
            r = S.core_scan(*j)
        else:
            geo, c, q, th, rule = j
            r = S.run(c, q, th, 'golden', rule, GEO[geo])
            r['geo'] = geo
        r['runtime_s'] = time.time() - t0
        with open(fn, 'w') as f:
            json.dump(r, f, indent=1, default=float)
        if kind == 'scan':
            print(f"scan {scan_key(*j)}: mesh {r['NB']} x {r['NY']}, T {r['T']}, sigma_tot {r['sigma_tot']:.3e}, inter {r['sigma_inter_x']:.3e}, gamma {r['sigma_gamma']:.3e}, "
                  f"|norm-1| {r['norm_err']:.1e}, {r['runtime_s']:.0f} s", flush=True)
        else:
            print(f"sector {sector_key(*j)}: T {r['T']}, head {r['head']:+.5f}, L_tr {r['L_tr']:.5f}, P_out {r['P_out']:.3e}, |norm-1| {r['norm_err']:.1e}, {r['runtime_s']:.0f} s", flush=True)
    print(f'worker {w} done', flush=True)
