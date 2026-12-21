"""POST-HOC runs (designed after the registered sector runs showed power outside the Gamma box that does not follow the row-direction
Fourier tail; scratch/diag2.py located it in the valley at (0, pi), which a one-row splice reaches without any roughness along the row).
Same sector runs as registered, repeated with the valley-resolved reading, plus S-cos-8 at q = 0.1 (packet twice as wide) so that one
rule has q L from 3.2 down to 0.8 in the bending geometry.  Usage: s_posthoc.py <worker>   -> results/posthoc/<key>.json"""
import json
import os
import sys
import time

import s_lib as S
import s_prereg as PR
from s_runs import sector_key, GEO

OUT = os.path.join(S.HERE, 'results', 'posthoc')
JOBS = [('B', PR.C_B, 0.1, 0.0, 'S-cos-8'), ('B', PR.C_B, 0.1, 0.0, 'S-cos-32')]
JOBS += [('A', PR.C_A, 0.4, 0.0, r) for r in ('S-cos-8', 'S-cos-32', 'S-cos-128', 'S-gauss-32', 'S-gauss-128', 'S-lin-128')]
JOBS += [('A', PR.C_A, 0.2, 0.0, 'S-cos-8'), ('A', PR.C_A, 0.2, 0.0, 'S-cos-32'), ('A', PR.C_A, 0.8, 0.0, 'S-cos-32'), ('A', PR.C_A, 0.8, 0.0, 'S-cos-8')]
JOBS += [('A', PR.C_A, 0.23, 0.2, 'S-cos-32'), ('A', 0.0, 0.4, 0.0, 'reflect')]

if __name__ == '__main__':
    w = int(sys.argv[1])
    os.makedirs(OUT, exist_ok=True)
    for j in JOBS[w::2]:
        geo, c, q, th, rule = j
        fn = os.path.join(OUT, sector_key(*j) + '.json')
        if os.path.exists(fn):
            continue
        t0 = time.time()
        r = S.run(c, q, th, 'golden', rule, GEO[geo], valleys=True)
        r.update(geo=geo, runtime_s=time.time() - t0)
        json.dump(r, open(fn, 'w'), indent=1, default=float)
        print(f"{sector_key(*j)}: L_tr {r['L_tr']:.5f}, valleys " + ', '.join(f'{k} {v:.2e}' for k, v in r['valleys'].items()) + f", {r['runtime_s']:.0f} s", flush=True)
