"""Burn-rule tests B1-B3a (Plan D, part 2).  Writes results/burn_tests.json and prints a table.
Thresholds: burn_thresholds.py (fixed before this file was first run).  Seeds: SEED_BASE.
Usage: python3 run_burn_tests.py        (about 6 min on 2 cores)"""
import json
import math
import os
import sys
import time

import _paths  # noqa: F401
import reference as qref                    # sim_quantum's state-vector reference (photons)
import burn_reference as ref
from burn_harness import (spec, exact_many, sample_many, pool, marginal, maxdiff, tv, pooled_z,
                          pooled_chi2, tv_sampled)
from burn_setups import HOLD_U, HOLD_L
from burn_thresholds import (EXACT_TOL, SAMPLE_Z, NOSIG_P, ABLATION_FAIL, NOSIG_TV_EXACT,
                             DUALITY_TOL, N_SIG, N_VIS, N_METER)

PI = math.pi
T0 = time.time()
ROWS, DATA = [], {}
NOUPD = {'burn_update': False}


def row(group, test, value, threshold, ok, note=''):
    ROWS.append(dict(group=group, test=test, value=value, threshold=threshold, result=ok, note=note))
    print(f'[{time.time() - T0:6.1f}s] {group:5s} {test:62s} {ok:22s} {value}  [{threshold}] {note}', flush=True)


def verdict(c):
    return 'PASS' if c else 'FAIL'


def abl(fails):
    return 'FAILS (as predicted)' if fails else 'does NOT fail'


def hits_key(seq, draws):
    """Reference click sequence (bools in draw order) -> tuple of (tick, cell) hits."""
    return tuple(d for d, h in zip(draws, seq) if h)


def main():
    P = pool()

    # ====================================================================== B1a exact
    T, D = 6, 20
    B = (3 + D, 1)
    conds = [('nodet', None), ('never', None), ('settle', 1), ('settle', 3)]
    DATA['b1a_exact'] = {}
    for (b, s) in ((0.2, 0.3), (0.0, 0.4)):
        jobs = [((m, tA, upd), spec('twosite_world', opts=({} if upd else NOUPD), mode=m,
                                    tA=tA or 1, b=b, s=s, T=T, D=D))
                for (m, tA) in conds for upd in (True, False)]
        ex = exact_many(jobs, P)
        draws = [(t, B) for t in range(T)]
        r = ref.record_mixture([0.5, 0.5], [[b + s] * T, [b] * T])
        r = {((hits_key(q, draws),),): p for q, p in r.items()}
        bob = {k: marginal(v[0], (1,)) for k, v in ex.items()}
        md = max(maxdiff(bob[(m, tA, True)], r) for (m, tA) in conds)
        tvm = max(tv(bob[(m1, t1, True)], bob[(m2, t2, True)]) for (m1, t1) in conds for (m2, t2) in conds)
        tag = f'b={b}, s={s}'
        row('B1a', f'two-site mass, {tag}: Bob record vs reference, 4 Alice conds (exact)',
            f'maxdiff={md:.1e}', f'<={EXACT_TOL}', verdict(md <= EXACT_TOL),
            f'{2 ** T} records; leaves {[ex[(m, tA, True)][1] for (m, tA) in conds]}')
        row('B1a', f'two-site mass, {tag}: Bob record, settle vs never vs no detector (exact)',
            f'max TV={tvm:.1e}', f'<={NOSIG_TV_EXACT}', verdict(tvm <= NOSIG_TV_EXACT))
        tva = tv(bob[('never', None, False)], bob[('settle', 1, False)])
        row('ABL', f'no amplitude update, two-site {tag}: settle(t=1) vs never (exact)',
            f'TV={tva:.3f}', f'fail if >={ABLATION_FAIL}', abl(tva >= ABLATION_FAIL))
        DATA['b1a_exact'][tag] = dict(maxdiff=md, tv_rule=tvm, tv_ablation=tva)

    # ====================================================================== B1b exact (EPR)
    b, s, T = 0.2, 0.3, 6
    B1, B2 = (22, 3), (24, 3)
    econds = [('none', 0.0, 1), ('a=0', 0.0, 1), ('a=pi/4', PI / 4, 1), ('a=pi/8', PI / 8, 1), ('a=0 late', 0.0, 2)]
    jobs = [((name, upd), spec('epr_world', opts=({} if upd else NOUPD), alice=(name != 'none'),
                               a=a, kA=kA, b=b, s=s, T=T))
            for (name, a, kA) in econds for upd in (True, False)]
    ex = exact_many(jobs, P)
    r = ref.record_mixture([0.5, 0.5], [[b + s, b] * T, [b, b + s] * T])
    d1, d2 = [(t, B1) for t in range(T)], [(t, B2) for t in range(T)]
    r = {((hits_key(q[0::2], d1), hits_key(q[1::2], d2)),): p for q, p in r.items()}
    bob = {k: marginal(v[0], (1,)) for k, v in ex.items()}
    names = [c[0] for c in econds]
    md = max(maxdiff(bob[(n, True)], r) for n in names)
    tvm = max(tv(bob[(n1, True)], bob[(n2, True)]) for n1 in names for n2 in names)
    row('B1b', 'photon-mass pair: Bob record vs reference, 5 Alice conds (exact)', f'maxdiff={md:.1e}',
        f'<={EXACT_TOL}', verdict(md <= EXACT_TOL), f'{4 ** T} records')
    row('B1b', 'photon-mass pair: Bob record vs Alice basis / timing / no measurement (exact)',
        f'max TV={tvm:.1e}', f'<={NOSIG_TV_EXACT}', verdict(tvm <= NOSIG_TV_EXACT))
    tva = tv(bob[('a=0', False)], bob[('a=pi/4', False)])
    tvb = tv(bob[('a=0', False)], bob[('none', False)])
    row('ABL', 'no amplitude update, photon-mass pair: basis a=0 vs a=pi/4 (exact)', f'TV={tva:.3f}',
        f'fail if >={ABLATION_FAIL}', abl(tva >= ABLATION_FAIL), f'a=0 vs none: TV={tvb:.3f}')
    DATA['b1b_exact'] = dict(maxdiff=md, tv_rule=tvm, tv_ablation=tva, tv_ablation_none=tvb)

    # ====================================================================== B1 sampled
    b, s, T, D, rad, t0 = 0.1, 0.3, 16, 40, 2, 4
    sconds = [('nodet', None), ('never', None), ('settle', 2), ('settle', 9)]
    jobs = [(('ts', m, tA, True), spec('twosite_world', mode=m, tA=tA or 1, b=b, s=s, T=T, D=D,
                                       radius=rad, t0=t0, keymode='reading'), N_SIG) for (m, tA) in sconds]
    jobs += [(('ts', m, tA, False), spec('twosite_world', opts=NOUPD, mode=m, tA=tA or 1, b=b, s=s, T=T,
                                         D=D, radius=rad, t0=t0, keymode='reading'), N_SIG)
             for (m, tA) in (('never', None), ('settle', 2))]
    sm = sample_many(jobs, P)
    nt, ncell = T - t0, 13
    cref = ref.count_mixture([0.5, 0.5], [[b + s] * nt + [b] * (nt * (ncell - 1)), [b] * (nt * ncell)])
    cref = {(k,): v for k, v in cref.items()}
    read = {k: marginal(v, (1,)) for k, v in sm.items()}
    cnt = {k: marginal(v, (2,)) for k, v in sm.items()}
    p, ncol = pooled_chi2([read[('ts', m, tA, True)] for (m, tA) in sconds])
    zs = [pooled_z(cnt[('ts', m, tA, True)], cref)[0] for (m, tA) in sconds]
    row('B1a', f'two-site mass, finite-resolution meter (13 cells, 12 ticks, read noise): 4 conds x {N_SIG}',
        f'chi2 p={p:.3f}', f'p>={NOSIG_P}', verdict(p >= NOSIG_P), f'{ncol} pooled reading bins')
    row('B1a', 'two-site mass, footprint burn count vs reference, each cond (sampled)',
        f'worst z={max(zs):.2f}', f'z<={SAMPLE_Z}', verdict(max(zs) <= SAMPLE_Z))
    pa, ncola = pooled_chi2([read[('ts', 'never', None, False)], read[('ts', 'settle', 2, False)]])
    row('ABL', f'no amplitude update, two-site meter reading: settle(t=2) vs never, 2 x {N_SIG}',
        f'chi2 p={pa:.1e}', f'fail if p<{NOSIG_P}', abl(pa < NOSIG_P))
    DATA['b1a_sampled'] = dict(params=dict(b=b, s=s, T=T, D=D, radius=rad, t0=t0), chi2_p=p, chi2_p_ablation=pa,
                               z=zs, hist={repr(k): {str(kk[0]): v for kk, v in read[k].items()} for k in read},
                               count={repr(k): {str(kk[0]): v for kk, v in cnt[k].items()} for k in cnt},
                               count_ref={str(k[0]): v for k, v in cref.items()})

    b, s, T, rad = 0.1, 0.3, 12, 2
    ec = [('none', 0.0, 2), ('a=0', 0.0, 2), ('a=pi/4', PI / 4, 2), ('a=0 late', 0.0, 6)]
    jobs = [(('epr', n, True), spec('epr_world', alice=(n != 'none'), a=a, kA=kA, b=b, s=s, T=T, radius=rad,
                                    keymode='reading'), N_SIG) for (n, a, kA) in ec]
    jobs += [(('epr', n, False), spec('epr_world', opts=NOUPD, alice=(n != 'none'), a=a, kA=kA, b=b, s=s, T=T,
                                      radius=rad, keymode='reading'), N_SIG) for (n, a, kA) in ec[:3]]
    sm = sample_many(jobs, P)
    read = {k: marginal(v, (1,)) for k, v in sm.items()}
    cnt = {k: marginal(v, (2,)) for k, v in sm.items()}
    cref = ref.count_mixture([1.0], [[b + s] * T + [b] * (T * 12)])
    cref = {(k,): v for k, v in cref.items()}
    p, ncol = pooled_chi2([read[('epr', n, True)] for (n, _, _) in ec])
    zs = [pooled_z(cnt[('epr', n, True)], cref)[0] for (n, _, _) in ec]
    row('B1b', f'photon-mass pair, finite-resolution meter on B1: 4 conds x {N_SIG}', f'chi2 p={p:.3f}',
        f'p>={NOSIG_P}', verdict(p >= NOSIG_P), f'{ncol} pooled reading bins')
    row('B1b', 'photon-mass pair, footprint burn count vs reference, each cond (sampled)',
        f'worst z={max(zs):.2f}', f'z<={SAMPLE_Z}', verdict(max(zs) <= SAMPLE_Z))
    pa, _ = pooled_chi2([read[('epr', n, False)] for (n, _, _) in ec[:3]])
    row('ABL', f'no amplitude update, photon-mass pair meter: none / a=0 / a=pi/4, 3 x {N_SIG}',
        f'chi2 p={pa:.1e}', f'fail if p<{NOSIG_P}', abl(pa < NOSIG_P))
    DATA['b1b_sampled'] = dict(params=dict(b=b, s=s, T=T, radius=rad), chi2_p=p, chi2_p_ablation=pa, z=zs,
                               hist={repr(k): {str(kk[0]): v for kk, v in read[k].items()} for k in read})

    # ====================================================================== B2 exact
    PH = [0.3, PI / 2, PI, 3 * PI / 2, 5.0]
    KS = [0, 1, 2, 3, 4]
    psets = [(0.2, 0.1, 1.0), (0.0, 0.15, 1.0), (0.4, 0.3, 1.0), (0.1, 0.2, 2.0)]
    DATA['b2_exact'] = {}
    for (b, s, m) in psets:
        jobs = [((K, phi), spec('hold_world', K=K, phi=phi, b=b, s=s, mass=m)) for K in KS for phi in PH]
        jobs += [((K, br), spec('hold_world', K=K, b=b, s=s, mass=m, branch=br)) for K in KS for br in 'UL']
        ex = exact_many(jobs, P)
        worst_joint = worst_v = worst_bc = worst_dual = 0.0
        vs = []
        for K in KS:
            pairs = [(b + s * m, b), (b, b + s * m)] * K
            dU, dL = [(t, HOLD_U) for t in range(K)], [(t, HOLD_L) for t in range(K)]
            for phi in PH:
                r = ref.hold_interference(pairs, phi)
                r = {((hits_key(q[0::2], dU), hits_key(q[1::2], dL)), det): p for (q, det), p in r.items()}
                worst_joint = max(worst_joint, maxdiff(ex[(K, phi)][0], r))
            pd = {phi: sum(p for k, p in ex[(K, phi)][0].items() if k[-1] == 'DE') for phi in PH}
            v_eng = abs(pd[3 * PI / 2] - pd[PI / 2]) / (pd[3 * PI / 2] + pd[PI / 2])
            v_ref = ref.visibility(pairs)
            rU, rL = marginal(ex[(K, 'U')][0], (0,)), marginal(ex[(K, 'L')][0], (0,))
            bc, dist = ref.bc_dist(rU, rL), tv(rU, rL)
            worst_v = max(worst_v, abs(v_eng - v_ref))
            worst_bc = max(worst_bc, abs(v_eng - bc))
            worst_dual = max(worst_dual, dist ** 2 + v_eng ** 2 - 1.0)
            vs.append(dict(K=K, V_engine=v_eng, V_ref=v_ref, BC_records=bc, D_records=dist))
        tag = f'b={b}, s={s}, m={m:g}'
        row('B2', f'hold+interfere {tag}: joint (record, detector) vs reference, K=0..4 x 5 phases',
            f'maxdiff={worst_joint:.1e}', f'<={EXACT_TOL}', verdict(worst_joint <= EXACT_TOL))
        row('B2', f'hold+interfere {tag}: visibility vs back-action prediction',
            f'max|dV|={worst_v:.1e}', f'<={EXACT_TOL}', verdict(worst_v <= EXACT_TOL),
            'V(K=4)=%.6f (ref %.6f)' % (vs[-1]['V_engine'], vs[-1]['V_ref']))
        row('B2', f'hold+interfere {tag}: V = overlap of the two branch records (trade-off identity)',
            f'max|V-BC|={worst_bc:.1e}', f'<={EXACT_TOL}', verdict(worst_bc <= EXACT_TOL))
        row('B2', f'hold+interfere {tag}: duality D^2+V^2<=1 (D = best meter)',
            f'max excess={worst_dual:.1e}', f'<={DUALITY_TOL}', verdict(worst_dual <= DUALITY_TOL),
            'K=4: D=%.4f V=%.4f' % (vs[-1]['D_records'], vs[-1]['V_engine']))
        DATA['b2_exact'][tag] = vs
    b, s, m, K = 0.4, 0.3, 1.0, 4
    jobs = [((phi,), spec('hold_world', opts=NOUPD, K=K, phi=phi, b=b, s=s, mass=m)) for phi in (PI / 2, 3 * PI / 2)]
    jobs += [((br,), spec('hold_world', opts=NOUPD, K=K, b=b, s=s, mass=m, branch=br)) for br in 'UL']
    ex = exact_many(jobs, P)
    pd = {phi: sum(p for k, p in ex[(phi,)][0].items() if k[-1] == 'DE') for phi in (PI / 2, 3 * PI / 2)}
    v_abl = abs(pd[3 * PI / 2] - pd[PI / 2]) / (pd[3 * PI / 2] + pd[PI / 2])
    d_abl = tv(marginal(ex[('U',)][0], (0,)), marginal(ex[('L',)][0], (0,)))
    exc = d_abl ** 2 + v_abl ** 2 - 1.0
    row('ABL', f'no amplitude update, hold+interfere b={b}, s={s}, K={K}: duality',
        f'V={v_abl:.4f}, D={d_abl:.4f}, D^2+V^2-1={exc:.3f}', f'fail if >={ABLATION_FAIL}', abl(exc >= ABLATION_FAIL),
        'meter reads which-branch, fringes untouched')
    DATA['b2_ablation'] = dict(V=v_abl, D=d_abl)

    # ====================================================================== B2 sampled
    ssets = [((0.2, 0.05), [0, 10, 20, 40]), ((0.1, 0.2), [0, 10, 20, 40]), ((0.0, 0.05), [10, 40])]
    jobs = [((b, s, K, phi), spec('hold_world', K=K, phi=phi, b=b, s=s), N_VIS)
            for ((b, s), ks) in ssets for K in ks for phi in (PI / 2, 3 * PI / 2)]
    sm = sample_many(jobs, P)
    DATA['b2_sampled'] = {}
    for ((b, s), ks) in ssets:
        worst, pts = 0.0, []
        for K in ks:
            pairs = [(b + s, b), (b, b + s)] * K
            f = {}
            for phi in (PI / 2, 3 * PI / 2):
                c = marginal(sm[(b, s, K, phi)], (1,))
                pr = ref.p_de(pairs, phi)
                z, n = pooled_z(c, {('DE',): pr, ('DN',): 1 - pr})
                worst = max(worst, z)
                f[phi] = c.get(('DE',), 0) / n
            v = f[3 * PI / 2] - f[PI / 2]
            sv = math.sqrt(sum(x * (1 - x) / N_VIS for x in f.values()))
            pts.append(dict(K=K, V_sampled=v, sV=sv, V_ref=ref.visibility(pairs)))
        tag = f'b={b}, s={s}'
        row('B2', f'hold+interfere {tag}: P(DE) at K={ks}, 2 phases x {N_VIS} (sampled)',
            f'worst z={worst:.2f}', f'z<={SAMPLE_Z}', verdict(worst <= SAMPLE_Z),
            '; '.join('K=%d V=%.3f+-%.3f (ref %.3f)' % (q['K'], q['V_sampled'], q['sV'], q['V_ref']) for q in pts))
        DATA['b2_sampled'][tag] = pts

    # finite-resolution meter vs the duality bound
    msets = [(0.1, 0.2, 20), (0.2, 0.05, 40)]
    jobs = [((b, s, K, br), spec('hold_world', K=K, b=b, s=s, branch=br, radius=1, keymode='reading'), N_METER)
            for (b, s, K) in msets for br in 'UL']
    sm = sample_many(jobs, P)
    DATA['b2_meter'] = []
    for (b, s, K) in msets:
        hU, hL = marginal(sm[(b, s, K, 'U')], (0,)), marginal(sm[(b, s, K, 'L')], (0,))
        d, sd = tv_sampled(hU, hL)
        v = ref.visibility([(b + s, b), (b, b + s)] * K)
        bound = math.sqrt(1 - v * v)
        row('B2', f'finite-resolution meter (5 cells, read noise) b={b}, s={s}, K={K}: D_meter vs sqrt(1-V^2)',
            f'D_meter={d:.3f}+-{sd:.3f}, bound={bound:.3f}', f'D-{SAMPLE_Z:g}sig<=bound',
            verdict(d - SAMPLE_Z * sd <= bound), f'V_ref={v:.3f}; D^2+V^2={d * d + v * v:.3f}')
        DATA['b2_meter'].append(dict(b=b, s=s, K=K, D_meter=d, sD=sd, V_ref=v, bound=bound,
                                     hist_U={str(k[0]): c for k, c in hU.items()},
                                     hist_L={str(k[0]): c for k, c in hL.items()}))

    # ====================================================================== B3a photons
    PH5 = [0.0, PI / 4, PI / 2, PI, 1.9]
    ex = exact_many([((phi,), spec('photon_mz_burning_world', phi=phi)) for phi in PH5], P)
    md = max(maxdiff(ex[(phi,)][0], qref.mach_zehnder(phi)) for phi in PH5)
    v = abs(ex[(0.0,)][0].get(('DE',), 0) - ex[(PI,)][0].get(('DE',), 0))
    row('B3a', 'photon MZ next to a burning superposed mass: fringe vs sim_quantum reference (exact)',
        f'maxdiff={md:.1e}, V={v:.10f}', f'<={EXACT_TOL}', verdict(md <= EXACT_TOL),
        f'leaves per phase {ex[(0.0,)][1]} (mass burns drawn every tick)')
    DATA['b3a'] = dict(maxdiff=md, V=v)

    P.close()
    P.join()
    out = dict(rows=ROWS, data=DATA, runtime_s=time.time() - T0)
    os.makedirs('results', exist_ok=True)
    with open('results/burn_tests.json', 'w') as f:
        json.dump(out, f, indent=1)
    good = sum(1 for r in ROWS if r['result'] in ('PASS', 'FAILS (as predicted)'))
    print(f'\n{good}/{len(ROWS)} rows as required.  runtime {time.time() - T0:.0f}s')


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
