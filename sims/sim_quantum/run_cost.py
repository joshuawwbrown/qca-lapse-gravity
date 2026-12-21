"""Cost metrics (plan item 5 and revision 10).  Writes results/cost.json.
  C1 per-test cost (peak amplitudes / packets per question, copy-ticks, board, wipe latency)
  C2 steady source: open questions over time, lifetimes incl. never-detected photons,
     board reads per tick, with and without garbage collection of dormant questions
  C3 growth vs scattering count (photon through n weak environment packets)
  C4 growth vs environment density under a steady source (shared environment packets)"""
import json
import math
import random
import time
from multiprocessing import Pool

import numpy as np

import setups
from engine import Engine, SampleChooser
from harness import exact

PI = math.pi


def one_run(builder, args, kwargs, opts, seed=1):
    w, rec = getattr(setups, builder)(*args, **kwargs)
    t = time.time()
    e = Engine(w, SampleChooser(random.Random(seed)), metrics=True, **opts).run()
    dt = time.time() - t
    return e, dt


# ------------------------------------------------------------------ C1
def c1(_):
    cfgs = {
        'T1 beam splitter': ('bs_world', (0.5,), {}),
        'T2 MZ': ('mz_world', (0.0,), {}),
        'T2 MZ + full marker': ('mz_world', (0.0,), dict(chis=(PI / 2,))),
        'T2 eraser (delayed)': ('mz_world', (0.0,), dict(chis=(PI / 2,), readout=PI / 4, release_tick=20)),
        'T2 4 weak markers': ('mz_world', (0.0,), dict(chis=(PI / 6,) * 4)),
        'T3 Bell A-first': ('bell_world', (0.0, ('pol', PI / 8), 2, 6), {}),
        'T3 Bell equal': ('bell_world', (0.0, ('pol', PI / 8), 4, 4), {}),
        'T3b Bell, Bob MZ': ('bell_world', (0.0, ('mz', 1.0), 4, 2), {}),
        'T4 GHZ (2,5,8)': ('ghz_world', ('xxx', (2, 5, 8)), {}),
        'T5 nested': ('nested_world', (0.0, PI / 2), {}),
        'T8 swap (CNOT)': ('swap_world', (0.0, PI / 8, 'gate'), {}),
        'T8 swap (linear, bosonic)': ('swap_world', (0.0, PI / 8, 'linear'), {}),
    }
    out = {}
    for name, (b, a, k) in cfgs.items():
        opts = dict(bosonic=True) if 'bosonic' in name else {}
        _, cost = exact(dict(builder=b, args=a, kwargs=k, opts=opts))
        out[name] = cost
    return out


# ------------------------------------------------------------------ C2
def c2(args):
    gc, env = args
    period, n = (1, 300) if env == 0 else (3, 100)
    e, dt = one_run('steady_world', (period, n, 12), dict(env_markers=env), dict(gc=gc))
    life_det = [c - b for (_q, b, c, r) in e.closed if r == 'resolved']
    life_dorm = [c - b for (_q, b, c, r) in e.closed if r == 'dormant']
    return dict(gc=gc, env=env, ticks=[m['t'] for m in e.m_ticks], open_q=[m['open_q'] for m in e.m_ticks],
                packets=[m['packets'] for m in e.m_ticks], amps=[m['amps'] for m in e.m_ticks],
                max_amps=[m['max_amps'] for m in e.m_ticks],
                board=[m['board'] for m in e.m_ticks], board_reads_total=e.board_reads, n_events=len(e.events), n_photons=n,
                ticks_run=len(e.m_ticks), copy_ticks=e.copy_ticks, peak_board=e.peak_board,
                wipe=sorted(set(e.wipe_latency)), n_detected=len(life_det), n_dormant_closed=len(life_dorm),
                n_open_end=len(e.qs), life_det=life_det, life_dormant=life_dorm, runtime=dt)


# ------------------------------------------------------------------ C3
def c3(args):
    n, sup, both, fac = args
    e, dt = one_run('corridor_world', (n, PI / 8, sup), dict(both_arms=both), dict(factorise=fac))
    return dict(n=n, superposed=sup, both=both, factorise=fac, peak_amps=e.peak_amps,
                peak_packets=e.peak_packets, copy_ticks=e.copy_ticks, runtime=dt, open_end=len(e.qs))


# ------------------------------------------------------------------ C4
def c4(args):
    n_env, period, fac = args
    e, dt = one_run('env_mz_world', (40, period, n_env, PI / 8), {}, dict(factorise=fac))
    det = {}
    for (_t, name, o, _q) in e.events:
        det[name] = det.get(name, 0) + 1
    return dict(n_env=n_env, period=period, factorise=fac, peak_amps=e.peak_amps, peak_packets=e.peak_packets,
                open_end=len(e.qs), end_amps=sum(len(q.amps) for q in e.qs.values()), merges=e.n_merges,
                runtime=dt, dets=det, max_amps_t=[m['max_amps'] for m in e.m_ticks])


def main():
    T0 = time.time()
    res = {}
    with Pool(2) as P:
        jobs3 = [(n, sup, both, fac) for n in range(0, 15) for (sup, both) in ((False, False), (True, False), (True, True))
                 for fac in (False, True) if not (both and n > 12)]
        r1 = P.map_async(c1, [None])
        r2 = P.map_async(c2, [(True, 0), (False, 0), (True, 2)])
        r3 = P.map_async(c3, jobs3, chunksize=1)
        r4 = P.map_async(c4, [(n, 4, fac) for n in (0, 1, 2, 3, 4, 5, 6, 8) for fac in (False, True)], chunksize=1)
        res['C1'] = r1.get()[0]
        print('C1 done', time.time() - T0, flush=True)
        res['C2'] = r2.get()
        print('C2 done', time.time() - T0, flush=True)
        res['C3'] = r3.get()
        print('C3 done', time.time() - T0, flush=True)
        res['C4'] = r4.get()
        print('C4 done', time.time() - T0, flush=True)
    res['runtime_s'] = time.time() - T0
    with open('results/cost.json', 'w') as f:
        json.dump(res, f, default=lambda o: repr(o))
    # brief printout
    for k, v in res['C1'].items():
        print(f'C1 {k:28s} {v}')
    for r in res['C2']:
        print(f"C2 gc={r['gc']} env={r['env']} photons={r['n_photons']} detections={r['n_events']} open_end={r['n_open_end']} closed_resolved={r['n_detected']} "
              f"dormant_closed={r['n_dormant_closed']} peak_open={max(r['open_q'])} max_amps={max(r['max_amps'])} "
              f"reads/tick={r['board_reads_total'] / r['ticks_run']:.1f} peak_board={r['peak_board']} wipe={r['wipe']} "
              f"life_det mean={np.mean(r['life_det']) if r['life_det'] else 'na'} life_dorm mean="
              f"{np.mean(r['life_dormant']) if r['life_dormant'] else 'na'} runtime={r['runtime']:.2f}s")
    for r in res['C3']:
        print(f"C3 n={r['n']:2d} sup={r['superposed']!s:5s} both={r['both']!s:5s} fac={r['factorise']!s:5s} "
              f"peak_amps={r['peak_amps']:6d} peak_packets={r['peak_packets']:3d} t={r['runtime']:.3f}s")
    for r in res['C4']:
        print(f"C4 n_env={r['n_env']} fac={r['factorise']!s:5s} peak_amps={r['peak_amps']} peak_packets={r['peak_packets']} "
              f"open_end={r['open_end']} end_amps={r['end_amps']} merges={r['merges']} t={r['runtime']:.2f}s dets={r['dets']}")
    print('runtime', res['runtime_s'])


if __name__ == '__main__':
    main()
