"""Runs the four sources and the scaling checks in the ten-tally box.  Run: python3 run_sources.py  (2 processes)

Primary estimator of a rate (fixed before the first run): energy left in free waves after the source is switched
off, divided by the driving time.  Secondary: least-squares slope over the second half of the driven part.
Output: results/sources.json (numbers), results/series.npz (time series for the plots), results/sources_stdout.log.
"""
import json
import math
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np  # noqa: E402

import c1_box  # noqa: E402
import c1_thresholds as TH  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
N, DT, R0, T = TH.N_MAIN, TH.DT, TH.R0_MAIN, TH.T_RUN


def jobs():
    j = []
    for s in TH.SEEDS_MAIN:
        j.append(('main_t00', dict(kind='t00', n=N, dt=DT, r0=R0, t_run=T, seed=s)))
    for s in TH.SEEDS_MAIN[:2]:
        j.append(('main_white_m', dict(kind='white_m', n=N, dt=DT, r0=R0, t_run=T, seed=s + 10)))
        j.append(('main_breathing', dict(kind='breathing', n=N, dt=DT, r0=R0, t_run=T, seed=s + 20)))
    for tau in TH.TAUS:
        for s in TH.SEEDS_MAIN[:2]:
            j.append((f'tavg_{tau:g}', dict(kind='t00_avg', n=N, dt=DT, r0=R0, t_run=T, seed=s + 30 + int(tau),
                                             n_avg=int(round(tau / DT)))))
    # scalings of source (i)
    j.append(('scale_R0=1', dict(kind='t00', n=48, dt=DT, r0=1.0, t_run=T, seed=41)))
    for s in (42, 43, 44):
        j.append(('scale_R0=2', dict(kind='t00', n=N, dt=DT, r0=2.0, t_run=T, seed=s)))
        j.append(('scale_N=48', dict(kind='t00', n=48, dt=DT, r0=R0, t_run=T, seed=s + 10)))
        j.append(('scale_S=4', dict(kind='t00', n=48, dt=DT, r0=R0, t_run=T, seed=s + 20, s_density=4.0)))
        j.append(('poisson_empty', dict(kind='t00_poisson', n=48, dt=DT, r0=R0, t_run=T, seed=s + 30,
                                        poisson=dict(b_dt=0.05))))
        j.append(('poisson_matter', dict(kind='t00_poisson', n=48, dt=DT, r0=R0, t_run=T, seed=s + 40,
                                         poisson=dict(b_dt=0.05, matter_frac=0.01))))
        j.append(('poisson_b=4x', dict(kind='t00_poisson', n=48, dt=DT, r0=R0, t_run=T, seed=s + 50, s_density=4.0,
                                       poisson=dict(b_dt=0.2))))
    for s in range(60, 66):
        j.append(('scale_N=32', dict(kind='t00', n=32, dt=DT, r0=R0, t_run=T, seed=s)))
    # time-step dependence of the GR-like energy of breathing burns
    for dt in (0.25, 0.125):
        for s in (70, 71):
            j.append((f'breathing_dt={dt:g}', dict(kind='breathing', n=32, dt=dt, r0=R0, t_run=100.0, seed=s)))
    return j


def work(job):
    name, kw = job
    t0 = time.time()
    r = c1_box.run(**kw)
    r['name'], r['runtime_s'] = name, time.time() - t0
    return r


def main():
    t0 = time.time()
    js = jobs()
    js.sort(key=lambda x: -x[1]['n'] ** 3 * x[1]['t_run'] / x[1]['dt'])
    print(f'{len(js)} runs', flush=True)
    res = []
    with Pool(2) as pool:
        for r in pool.imap_unordered(work, js, chunksize=1):
            res.append(r)
            print(f"{r['name']:<18} N={r['n']} R0={r['r0']} dt={r['dt']} seed={r['seed']}: free-wave rate hb00 "
                  f"{r['e_00_free_rate']:.4e}, positive {r['e_pos_free_rate']:.4e}, GR-like {r['e_gr_free_rate']:.4e}, "
                  f"TT {r['e_tt_free_rate']:.4e}; constraint/|d_t hb| {r['c_over_v_last_driven']:.2e}; "
                  f"{r['runtime_s']:.0f} s", flush=True)
    scal, series = [], {}
    for i, r in enumerate(sorted(res, key=lambda r: (r['name'], r['seed']))):
        scal.append({k: (v if not isinstance(v, (np.floating, np.integer)) else float(v))
                     for k, v in r.items() if not isinstance(v, np.ndarray)})
        for k, v in r.items():
            if isinstance(v, np.ndarray):
                series[f"{r['name']}|{r['seed']}|{k}"] = v
    json.dump(dict(runs=scal, wall_s=time.time() - t0, cpu_s=sum(r['runtime_s'] for r in res)),
              open(os.path.join(HERE, 'results', 'sources.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(HERE, 'results', 'series.npz'), **series)
    print(f'wall {time.time() - t0:.0f} s, summed run time {sum(r["runtime_s"] for r in res):.0f} s')


if __name__ == '__main__':
    sys.exit(main())
