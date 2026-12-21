"""Item 5b driver: evenness of the cell count under staggered growth, by block size, for clock variants A, B, C and
the phase-mixing candidate D.  Engine: grow_regions (copy of sim_timeslice/grow.c, see its header)."""
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import _paths5
sys.path.insert(0, os.path.join(_paths5.BASE, 'sim_timeslice'))
from meshlib import kuhn_torus, write_start  # noqa: E402

TH = _paths5.load_thresholds()
RES = os.path.join(_paths5.ROOT, 'results')
WORK = os.path.join(RES, 'item5b_work')
GROW = os.path.join(_paths5.HERE, 'grow_regions')
GROW0 = os.path.join(_paths5.BASE, 'sim_timeslice', 'grow')
OUT, DATA = [], {}
M = 12
SNAPS = (7.5, 8.5, 9.5)                                     # pre-registered instants (mid-period)
FINE = tuple(round(float(u), 4) for u in np.linspace(8.5125, 9.4875, 40))   # amendment A3: one whole period, 40 instants
ALL = tuple(sorted(SNAPS + FINE))
VARIANTS = {'A inherited phase': ['offset=0'], 'B second child +0.618': ['offset=0.618'], 'C reset at birth': ['clock=reset'], 'D halved phases': ['mix=halve']}


def say(s=''):
    print(s)
    OUT.append(s)


def grow(binary, start, prefix, *args):
    r = subprocess.run([binary, start, prefix, 'vg=0', 'dg=0', 'P0=60', 'r=1.1', *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-400:])
    return [json.loads(l) for l in r.stdout.splitlines() if l.startswith('{')]


def block_cv(reg, side):
    """cv of the count per block of side^3 cubes (side = 0: single tetrahedra)."""
    if side == 0:
        c = reg.astype(float)
    else:
        cube = reg.reshape(M, M, M, 6).sum(axis=3).astype(float)
        n = M//side
        c = cube.reshape(n, side, n, side, n, side).sum(axis=(1, 3, 5)).ravel()
    return float(c.std()/c.mean()), len(c)


def main():
    t0 = time.time()
    os.makedirs(WORK, exist_ok=True)
    ok_all = True
    # ---------------------------------------------------------------- the copy reproduces round C
    k6 = os.path.join(_paths5.BASE, 'sim_timeslice', 'out', 'kuhn6_ph.start')
    a = grow(GROW, k6, os.path.join(WORK, 'rep_new'), 'offset=0', 'snaps=6,6.5')
    b = grow(GROW0, k6, os.path.join(WORK, 'rep_old'), 'offset=0', 'snaps=6,6.5')
    same = all(x[k] == y[k] for x, y in zip(a, b) for k in x if k != 'cpu_s')
    cv65 = a[1]['region_count_cv']
    ok = same and abs(cv65 - TH.B5_REPRO[0]) <= TH.B5_REPRO[1]
    ok_all &= ok
    say('== 5b.0 the copy of grow.c reproduces round C ==')
    say(f"   variant A on kuhn6_ph, u = 6.5: region cv {cv65:.5f} (round C table: {TH.B5_REPRO[0]}); every snapshot field equal to the original binary's: {same}: {'PASS' if ok else 'FAIL'}")
    DATA['repro'] = dict(cv=cv65, identical=bool(same), ok=bool(ok))

    # ---------------------------------------------------------------- starts
    X, T = kuhn_torus(M)
    nt = len(T)
    rng = np.random.default_rng(TH.SEED)
    cube_x = (np.arange(nt)//6)//(M*M)
    starts = {'independent phases': rng.random(nt), 'one long wave': 0.5 + 0.45*np.sin(2*np.pi*(cube_x + 0.5)/M)}
    for nm, ph in starts.items():
        write_start(os.path.join(WORK, nm.replace(' ', '_') + '.start'), X, T, np.zeros(nt), ph, np.arange(nt), float(M))
    jobs = [(sn, vn) for sn in starts for vn in VARIANTS]

    def one(job):
        sn, vn = job
        tag = (sn + '_' + vn.split()[0]).replace(' ', '_')
        t1 = time.time()
        snaps = grow(GROW, os.path.join(WORK, sn.replace(' ', '_') + '.start'), os.path.join(WORK, tag), *VARIANTS[vn],
                     'snaps=' + ','.join(str(u) for u in ALL), 'regdump=' + os.path.join(WORK, tag), f'series={os.path.join(WORK, tag)}.series')
        regs = [np.fromfile(os.path.join(WORK, f'{tag}_{i}.reg'), np.int64) for i in range(len(ALL))]
        for i in range(len(ALL)):
            os.remove(os.path.join(WORK, f'{tag}_{i}.reg'))
        ser = np.loadtxt(os.path.join(WORK, tag + '.series'))
        return job, snaps, regs, ser, time.time() - t1

    with ThreadPoolExecutor(2) as ex:
        results = list(ex.map(one, jobs))

    sides = (0,) + tuple(TH.B5_BLOCK_SIDES)
    ntets = {0: 1, **{s: 6*s**3 for s in TH.B5_BLOCK_SIDES}}
    say(f"\n== 5b.1 cv of the cell count per block, Kuhn torus {M}^3 cubes = {nt} lineages, pre-registered instants u = {SNAPS} and 40 instants over u = 8.5-9.5 ==")
    say('   block = 1 tetrahedron, then cubes of side ' + ', '.join(str(s) for s in TH.B5_BLOCK_SIDES) + '  (tetrahedra per block: ' + ', '.join(str(ntets[s]) for s in sides) + ')')
    table = {}
    P0, RR = 60.0, 1.1
    S = lambda u: P0*(RR**u - 1)/(RR - 1)
    for (sn, vn), snaps, regs, ser, dt in results:
        row, fine = {}, []
        for u, reg, snp in zip(ALL, regs, snaps):
            assert reg.sum() == snp['tets'] and abs(snp['u'] - u) < 1e-3
            cvs = [block_cv(reg, s)[0] for s in sides]
            if u in SNAPS:
                row[u] = cvs
            if u in FINE:
                fine.append(cvs)
        fine = np.array(fine)
        mid = np.sqrt(np.mean([np.array(row[u])**2 for u in SNAPS], axis=0))
        rms, mx = np.sqrt((fine**2).mean(axis=0)), fine.max(axis=0)
        x = np.log([ntets[s] for s in sides])
        good = rms > 1e-9
        slope = float(np.polyfit(x[good], np.log(rms[good]), 1)[0]) if good.sum() >= 3 else float('nan')
        goodm = mid > 1e-9
        slope_mid = float(np.polyfit(x[goodm], np.log(mid[goodm]), 1)[0]) if goodm.sum() >= 3 else float('nan')
        jump = float((ser[1:, 1]/ser[:-1, 1]).max())
        bygen = {}
        for g in range(3, 10):                      # single-lineage cv per tick, by generation (from the series file)
            sel = ser[(ser[:, 0] >= S(g)) & (ser[:, 0] < S(g + 1)), 2]
            if len(sel):
                bygen[g] = (float(np.sqrt((sel**2).mean())), float(sel.max()))
        table[(sn, vn)] = dict(cv={str(u): row[u] for u in SNAPS}, mid=mid.tolist(), rms=rms.tolist(), max=mx.tolist(), slope=slope, slope_mid=slope_mid, max_tick_jump=jump,
                               tets=int(snaps[-1]['tets']), bygen=bygen, fine_u=list(FINE), fine=fine.tolist(),
                               forced_early_share=snaps[-1]['forced_early']/max(1, snaps[-1]['forced'] + snaps[-1]['own']), seconds=dt)
        say(f"   {sn:18s} | {vn:22s} | pre-registered instants, rms: " + ', '.join(f'{v:.2e}' for v in mid) + f" | slope {slope_mid:+.2f}")
        say(f"   {'':18s} | {'':22s} | whole period u = 8.5-9.5, rms: " + ', '.join(f'{v:.2e}' for v in rms) + f" | slope {slope:+.2f} | max over time: " + ', '.join(f'{v:.2e}' for v in mx)
            + f" | largest one-tick jump of N x{jump:.3f} | {dt:.0f} s")
    DATA['table'] = {f'{sn} | {vn}': v for (sn, vn), v in table.items()}
    DATA['sides'], DATA['ntets'] = list(sides), [ntets[s] for s in sides]

    # ---------------------------------------------------------------- verdicts against the pre-registration
    say('\n== 5b.2 against the pre-registration (statistic: pre-registered instants; in brackets: whole period, amendment A3) ==')
    tA, tAw = table[('independent phases', 'A inherited phase')], table[('one long wave', 'A inherited phase')]
    okA = tA['slope_mid'] <= TH.B5_SLOPE_MAX and tA['slope'] <= TH.B5_SLOPE_MAX
    okAw = tAw['slope_mid'] > TH.B5_SLOPE_MAX and tAw['slope'] > TH.B5_SLOPE_MAX
    say(f"   A, independent phases: single-lineage cv {tA['mid'][0]:.3f} [{tA['rms'][0]:.3f}], slope {tA['slope_mid']:+.2f} [{tA['slope']:+.2f}] (declines if <= {TH.B5_SLOPE_MAX}): {'declines, as predicted' if okA else 'does NOT decline'}")
    say(f"   A, one long wave: slope {tAw['slope_mid']:+.2f} [{tAw['slope']:+.2f}], cv at the largest block {tAw['mid'][-1]:.3f} [{tAw['rms'][-1]:.3f}]: {'does not decline, as predicted' if okAw else 'declines (NOT as predicted)'}")
    tC = {sn: table[(sn, 'C reset at birth')] for sn in starts}
    okC_mid = all(max(t['mid']) <= 0.003 for t in tC.values())
    okC = all(max(t['max']) <= 0.003 for t in tC.values())
    say(f"   C: largest cv at any size, pre-registered instants {max(max(t['mid']) for t in tC.values()):.1e}; whole period: rms " + ', '.join(f"{sn}: {max(t['rms']):.1e}" for sn, t in tC.items())
        + ", max " + ', '.join(f"{sn}: {max(t['max']):.1e}" for sn, t in tC.items()) + f" (pre-registered <= 0.003): {'as predicted' if (okC and okC_mid) else 'NOT as predicted'}; one-tick jump of N x{max(t['max_tick_jump'] for t in tC.values()):.2f}")
    tD = {sn: table[(sn, 'D halved phases')] for sn in starts}
    dcv = {sn: tD[sn]['cv'][str(SNAPS[-1])][0] for sn in starts}
    dmax = {sn: tD[sn]['max'][0] for sn in starts}
    okD = all(v <= TH.B5_D_CV_MAX for v in dcv.values()) and all(v <= TH.B5_D_CV_MAX for v in dmax.values())
    say(f"   D (hypothesis): single-lineage cv at u = {SNAPS[-1]}: " + ', '.join(f'{sn}: {v:.4f}' for sn, v in dcv.items()) + "; largest over the whole period: " + ', '.join(f'{sn}: {v:.4f}' for sn, v in dmax.items())
        + f" (needed <= {TH.B5_D_CV_MAX} for both): {'holds' if okD else 'FAILS'}")
    say("      (at exactly mid-period every lineage of D has split the same number of cells, so the pre-registered instants read zero by construction)")
    for sn in starts:
        say(f"   D, {sn}: single-lineage cv by generation 5..9 (rms, max over its ticks): " + '; '.join(f"{g}: {tD[sn]['bygen'][g][0]:.1e}, {tD[sn]['bygen'][g][1]:.1e}" for g in range(5, 10) if g in tD[sn]['bygen']))
    g_fit = [g for g in range(5, 10) if g in tD['independent phases']['bygen']]
    dslope = float(np.polyfit(g_fit, np.log2([tD['independent phases']['bygen'][g][1] for g in g_fit]), 1)[0])
    say(f"      fitted: max cv changes by a factor 2^({dslope:+.2f}) per generation")
    for sn in starts:
        tb = table[(sn, 'B second child +0.618')]
        say(f"   B, {sn}: single-lineage cv rms {tb['rms'][0]:.4f}, max {tb['max'][0]:.3f}; largest block rms {tb['rms'][-1]:.2e}; slope {tb['slope']:+.2f}")
    DATA['verdicts'] = dict(A_declines=bool(okA), A_wave_flat=bool(okAw), C_small=bool(okC and okC_mid), D_hypothesis=bool(okD), D_cv=dcv, D_max=dmax, D_log2_per_generation=dslope)

    # ---------------------------------------------------------------- what the sky allows
    say('\n== 5b.3 against the Planck isocurvature limits (cell-count contrast read as an isocurvature contrast; mapping not derived) ==')
    say('   uses the whole-period rms; "pattern" = the scale over which start phases are coherent, in Mpc today')
    DATA['sky'] = {}
    for (sn, vn), t in table.items():
        cv1, p = t['rms'][0], t['slope']
        line = []
        for k, lim in TH.B5_LIMIT.items():
            L = math.pi/k
            if max(t['rms']) <= lim:
                line.append(f"k = {k}/Mpc: passes at this generation for any pattern size")
                size = float('inf')
            elif sn == 'one long wave':
                line.append(f"k = {k}/Mpc: FAILS, pattern-scale cv {t['rms'][-1]:.1e} vs {lim:.1e}")
                size = 0.0
            elif not (p < -0.05):
                line.append(f"k = {k}/Mpc: no decline; cv {t['rms'][-1]:.1e} vs {lim:.1e}")
                size = 0.0
            else:
                size = L*(lim/cv1)**(-1.0/(3*p))
                line.append(f"k = {k}/Mpc: needs pattern <= {size:.2g} Mpc")
            DATA['sky'][f'{sn} | {vn} | {k}'] = size
        say(f"   {sn:18s} | {vn:22s} | " + '; '.join(line))
    dref = tD['independent phases']['bygen'][9][1]
    need = {k: 9 + math.log2(dref/lim)/(-dslope) for k, lim in TH.B5_LIMIT.items()} if dslope < 0 else {}
    if need:
        say(f"   D: max single-lineage cv {dref:.1e} at generation 9; at the fitted rate it is under the limits after about " + ', '.join(f"{g:.0f} generations (k = {k}/Mpc)" for k, g in need.items())
            + " from the moment the phases were set, whatever the pattern size")
    DATA['D_generations_needed'] = {str(k): v for k, v in need.items()}
    DATA['pass'] = bool(ok_all and okA and okAw and okC and okC_mid)
    DATA['runtime_s'] = time.time() - t0
    say(f"\nITEM 5b: copy reproduces round C: {ok}; pre-registered expectations: A {'as predicted' if (okA and okAw) else 'NOT as predicted'}, C {'as predicted' if (okC and okC_mid) else 'NOT as predicted'}; "
        f"hypothesis for D: {'holds' if okD else 'fails'}   (runtime {DATA['runtime_s']:.0f} s)")
    json.dump(DATA, open(os.path.join(RES, 'item5b.json'), 'w'), indent=1)
    open(os.path.join(RES, 'item5b.txt'), 'w').write('\n'.join(OUT) + '\n')
    for f in os.listdir(WORK):                       # keep the count dumps, drop the start meshes
        if f.endswith('.start'):
            os.remove(os.path.join(WORK, f))


if __name__ == '__main__':
    main()
