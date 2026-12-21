"""Item 4 (Test 2 engine work): tests of the photon-burn engine.  Thresholds: ../thresholds.py and the unchanged
sim_quantum / sim_burns thresholds.  Writes ../results/item4_tests.json and prints a table.
Usage: python3 run_photon_tests.py
"""
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
import zlib
from collections import Counter

import _paths4  # noqa: F401
import setups as qsetups                         # sim_quantum worlds (unchanged)
import burn_setups                               # sim_burns worlds (unchanged)
import burn_reference as bref                    # sim_burns' engine-free reference
import photon_reference as pref
import photon_setups as PS
from engine import Engine, SampleChooser, enumerate_runs, E as EAST, N as NORTH
from burn_engine import BurnEngine
from burn_harness import marginal, maxdiff, tv, pooled_z, pooled_chi2
from photon_burn_engine import PhotonBurnEngine, PLUS, POINT
from thresholds import EXACT_TOL, SAMPLE_Z, NOSIG_P, ABLATION_FAIL        # sim_quantum's
from burn_thresholds import DUALITY_TOL
import importlib.util
_spec = importlib.util.spec_from_file_location('edge_thresholds', os.path.join(_paths4.ROOT, 'thresholds.py'))
TH = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(TH)

PI = math.pi
T0 = time.time()
ROWS, DATA = [], {}


def row(group, test, value, threshold, ok, note=''):
    ROWS.append(dict(group=group, test=test, value=value, threshold=threshold, result=ok, note=note))
    print(f'[{time.time() - T0:6.1f}s] {group:4s} {test:78s} {ok:22s} {value}  [{threshold}] {note}', flush=True)


def verdict(c):
    return 'PASS' if c else 'FAIL'


def abl(fails):
    return 'FAILS (as predicted)' if fails else 'does NOT fail'


def exact(w, rec, cls=PhotonBurnEngine, two_arg=True, **opts):
    return enumerate_runs(lambda ch: cls(w, ch, **opts), (lambda e: rec(e, None)) if two_arg else rec)


def expect(dist, i=0):
    return sum(p*k[i] for k, p in dist.items())


# ---------------------------------------------------------------- sampling on 2 cores
def _chunk(args):
    builder, kwargs, opts, n, seed = args
    w, rec = getattr(PS, builder)(**kwargs)
    rng = random.Random(seed)
    ch = SampleChooser(rng)
    c = Counter()
    for _ in range(n):
        c[rec(PhotonBurnEngine(w, ch, **opts).run(), None)] += 1
    return c


def sample_many(jobs, pool, chunk=5000):
    tasks, owners = [], []
    for tag, builder, kwargs, opts, n in jobs:
        k = 0
        while n > 0:
            m = min(chunk, n)
            tasks.append((builder, kwargs, opts, m, zlib.crc32(repr((TH.I4_SEED_BASE, tag, k)).encode())))
            owners.append(tag)
            n -= m
            k += 1
    out = {tag: Counter() for tag, *_ in jobs}
    for tag, c in zip(owners, pool.imap(_chunk, tasks, chunksize=1)):
        out[tag].update(c)
    return out


def interf_ref(draws, phi):
    """joint (record, detector) reference from sim_burns' hold_interference; draws = [(key, p_U, p_L)]"""
    r = bref.hold_interference([(pu, pl) for _k, pu, pl in draws], phi)
    return {(tuple(sorted(k for (k, _a, _b), h in zip(draws, seq) if h)), det): p for (seq, det), p in r.items()}


def vis(dist_by_phi):
    p1 = sum(p for k, p in dist_by_phi[PI/2].items() if k[-1] == 'DE')
    p3 = sum(p for k, p in dist_by_phi[3*PI/2].items() if k[-1] == 'DE')
    return abs(p3 - p1)/(p3 + p1)


def main():
    pool = mp.get_context('fork').Pool(2)

    # ====================================================================== R  regression: same engine without photon energy
    worst, nrow, leaves_same = 0.0, 0, True
    cases = [(burn_setups.twosite_world, dict(mode='settle', tA=1, T=4, D=20), BurnEngine, True, {}),
             (burn_setups.twosite_world, dict(mode='never', T=4, D=20), BurnEngine, True, {}),
             (burn_setups.twosite_world, dict(mode='settle', tA=1, T=4, D=20), BurnEngine, True, dict(burn_update=False)),
             (burn_setups.epr_world, dict(alice=True, a=0.3, T=3), BurnEngine, True, {}),
             (burn_setups.hold_world, dict(K=2, phi=0.7), BurnEngine, True, {}),
             (burn_setups.hold_world, dict(K=3, phi=2.1, b=0.0, s=0.15), BurnEngine, True, {}),
             (burn_setups.photon_mz_burning_world, dict(phi=0.9), BurnEngine, True, {}),
             (qsetups.mz_world, dict(phi=0.7), Engine, False, {}),
             (qsetups.mz_world, dict(phi=0.7, chis=(0.4,)), Engine, False, {}),
             (qsetups.bs_world, dict(T=0.3), Engine, False, {}),
             (qsetups.hom_world, dict(), Engine, False, dict(bosonic=True)),
             (qsetups.hom_world, dict(), Engine, False, {}),
             (qsetups.bell_world, dict(a=0.0, bob=('pol', 0.39), kA=1, kB=1), Engine, False, {})]
    for builder, kw, base, two, opts in cases:
        w, rec = builder(**kw)
        d0, n0 = exact(w, rec, base, two, **opts)
        d1, n1 = exact(w, rec, PhotonBurnEngine, two, **opts)
        worst = max(worst, maxdiff(d0, d1)); nrow += 1; leaves_same &= (n0 == n1)
    row('R', f'{nrow} existing sim_quantum / sim_burns worlds: PhotonBurnEngine vs Engine / BurnEngine (exact)',
        f'maxdiff={worst:.1e}, same leaf counts: {leaves_same}', f'<={TH.I4_REGRESSION_TOL}', verdict(worst <= TH.I4_REGRESSION_TOL and leaves_same))
    DATA['regression'] = dict(maxdiff=worst, cases=nrow, leaves_same=bool(leaves_same))

    # ====================================================================== L  deterministic cost ledger
    w, rec = PS.straight_world(5, E0=0.7, s=0.3, kick=0.5, keymode='cost')
    d, n = exact(w, rec)
    okL = len(d) == 1 and all(abs(c - 0.7) < 1e-12 for c in next(iter(d)))
    w, rec = PS.two_arm_world('nodet', T=4, D=12)
    costs = set()
    enumerate_runs(lambda ch: PhotonBurnEngine(w, ch), lambda e: costs.add(tuple(round(c, 12) for _t, c in e.cost)))
    okL2 = costs == {(1.0,)*4}
    row('L', 'deterministic T cost: E per hop in every branch and every run (straight path; two-arm superposition)',
        f'{n} runs -> {len(d)} ledger; superposed photon: {len(costs)} ledger', 'one ledger, = E x hops', verdict(okL and okL2),
        'the cost carries no which-branch information')
    DATA['ledger'] = dict(ok=bool(okL and okL2))

    # ====================================================================== G  gravity of light from the record
    K, E0, s = 6, 0.7, 0.3
    at = (7.5, 11.0)
    cells = [(x, y) for x in range(2, 16) for y in range(5, 12) if (x, y) != at]
    mk = lambda name, kind, npr=None: dict(name=name, at=at, cells=cells, t0=0, t1=99, kind=kind, nprime=npr, axis=(0, -1))
    meters = [mk('static', 'static'), mk('par', 'photon', (1, 0)), mk('anti', 'photon', (-1, 0)), mk('perp', 'photon', (0, 1))]
    path = [((5 + t, 8), EAST) for t in range(K)]
    w, rec = PS.straight_world(K, E0=E0, s=s, meters=meters, keymode='tally')
    d, n = exact(w, rec)
    got = [expect(d, i) for i in range(4)]
    dust = pref.pull_expectation(path, E0, POINT, at, (0, -1), lambda dd: 1.0)
    want = [2*dust, 0.0, 4*dust, 1*dust]
    relerr = max(abs(g - x)/dust for g, x in zip(got, want))
    sd = math.sqrt(sum(p*(k[0] - got[0])**2 for k, p in d.items()))
    row('G', f'photon passing a static body: pull from the burn record / pull of dust of mass E on the same cells (exact mean, {n} runs)',
        f'{got[0]/dust:.9f}', '2 (4GEm/bc^3), rel 1e-9', verdict(abs(got[0]/dust - 2) <= TH.I4_GRAVITY_TOL), f'single-run sd / mean = {sd/got[0]:.2f}')
    row('G', 'pull on a test photon: parallel / across / antiparallel, in units of the pull of dust of the same energy on light',
        f'{got[1]/dust:.9f} / {got[3]/dust:.9f} / {got[2]/dust:.9f}', '0 / 1 / 4, 1e-9', verdict(relerr <= TH.I4_GRAVITY_TOL))
    w, rec = PS.straight_world(2, E0=E0, s=s, kernel=PLUS, meters=meters[:1], keymode='tally')
    d2, n2 = exact(w, rec)
    want2 = pref.pull_expectation([((5, 8), EAST), ((6, 8), EAST)], E0, PLUS, at, (0, -1), lambda dd: 2.0, cells=set(cells))
    row('G', f'same with the blur kernel (5 sites per tick, {n2} runs): mean pull vs reference', f'rel diff={abs(expect(d2)/want2 - 1):.1e}',
        f'<={TH.I4_GRAVITY_TOL}', verdict(abs(expect(d2)/want2 - 1) <= TH.I4_GRAVITY_TOL))
    w, rec = PS.mass_world(3, m=1.3, s=0.2, meters=[mk('static', 'static'), mk('par', 'photon', (1, 0))])
    d3, _ = exact(w, rec)
    wm = 3*1.3*(-(8 - 11.0))/((10 - 7.5)**2 + 9)**1.5
    row('G', 'matter at rest read by the same meters (dust normalisation): mean pull / (m x ticks x weight)',
        f'{expect(d3, 0)/wm:.9f}, on a photon {expect(d3, 1)/wm:.9f}', '1, 1', verdict(abs(expect(d3, 0)/wm - 1) < 1e-9 and abs(expect(d3, 1)/wm - 1) < 1e-9))
    w, rec = PS.straight_world(K, E0=E0, s=s, meters=meters, keymode='tally')
    dn, _ = exact(w, rec, source='none')
    row('ABL', 'variant "no photon burns" (rule so far): pull of light on a static body', f'{expect(dn, 0)/dust:.3f} x dust',
        'fails if not 2', abl(abs(expect(dn, 0)/dust - 2) > 0.05), 'light does not gravitate')
    w, rec = PS.straight_world(K, E0=E0, s=s, meters=meters, keymode='meanshare')
    dm, nm = exact(w, rec, source='meanshare')
    row('G', 'variant "mean-share sourcing": pull of light on a static body (no record, no noise)', f'{expect(dm, 0)/dust:.9f} x dust in {nm} run(s)',
        '2', verdict(abs(expect(dm, 0)/dust - 2) < 1e-9), 'right mean; see N for its signalling')
    pc = [(5 + t, 8) for t in range(4)]
    mf = dict(name='static', at=at, cells=pc, t0=0, t1=3, kind='static', axis=(0, -1))
    smf = sample_many([('gfloor', 'straight_world', dict(K=4, E0=E0, s=s, floor=0.05, meters=[mf], keymode='tally'), {}, TH.I4_N_VIS)], pool)['gfloor']
    nn = sum(smf.values()); mean = sum(k[0]*c for k, c in smf.items())/nn
    sdm = math.sqrt(sum(c*(k[0] - mean)**2 for k, c in smf.items())/nn/nn)
    wantf = pref.pull_expectation([(c, EAST) for c in pc], E0, POINT, at, (0, -1), lambda dd: 2.0)
    row('G', f'floor-dominated burns (floor 0.05 per site and direction): mean pull after subtracting the floor, {nn} runs (sampled)',
        f'{mean/wantf:.3f} +- {sdm/wantf:.3f} of 2 x dust', f'z<={SAMPLE_Z}', verdict(abs(mean - wantf) <= SAMPLE_Z*sdm), f'single-run sd / mean = {sdm*math.sqrt(nn)/wantf:.1f}')
    DATA['gravity_floor'] = dict(mean_over_pred=mean/wantf, se=sdm/wantf)
    bs = pref.beam_pull_sum(5, 4000)
    row('G', 'lattice sum for a long straight beam at impact parameter b = 5 cells: pull x b / (energy per cell)', f'{bs*5:.6f}', '4', verdict(abs(bs*5 - 4) < 1e-3))
    DATA['gravity'] = dict(ratio_static=got[0]/dust, par=got[1]/dust, perp=got[3]/dust, anti=got[2]/dust, sd_over_mean=sd/got[0],
                           none=expect(dn, 0)/dust, meanshare=expect(dm, 0)/dust, beam_sum_times_b=bs*5)

    # ====================================================================== N  no-signalling
    conds = [('nodet', 2), ('det', 1), ('det', 3)]
    for label, ker, kick, T in (('one-cell kernel, kick 0.5', POINT, 0.5, 4), ('blur kernel, no kick', PLUS, 0.0, 3)):
        bob = {}
        for (m, kA) in conds:
            if kA > T:
                continue
            w, rec = PS.two_arm_world(m, kA=kA, s=0.3, kernel=ker, kick=kick, T=T, D=12)
            d, n = exact(w, rec)
            bob[(m, kA)] = marginal(d, (1,))
        mk_ = pref.markov_records((T + 5 + 12, T + 3), 0, T, 0.3, 1.0, ker, kick)
        r = {}
        for (recd, _fin), p in mk_.items():
            r[(recd,)] = r.get((recd,), 0.0) + 0.5*p
        r[((),)] = r.get(((),), 0.0) + 0.5
        md = max(maxdiff(b_, r) for b_ in bob.values())
        tvm = max(tv(a_, b_) for a_ in bob.values() for b_ in bob.values())
        row('N', f'photon in two far arms, {label}: Bob\'s burn record vs reference, {len(bob)} Alice conditions (exact)',
            f'maxdiff={md:.1e}', f'<={EXACT_TOL}', verdict(md <= EXACT_TOL), f'{len(r)} records')
        row('N', f'photon in two far arms, {label}: Bob\'s record, Alice detects early / late / never (exact)',
            f'max TV={tvm:.1e}', f'<={TH.I4_NOSIG_SHIFT}', verdict(tvm <= TH.I4_NOSIG_SHIFT))
        DATA.setdefault('nosig_exact', {})[label] = dict(maxdiff=md, tv=tvm)
    # floor-dominated burns, Bob reads one cell
    bob = {}
    for (m, kA) in conds:
        w, rec = PS.two_arm_world(m, kA=kA, s=0.1, floor=0.2, T=3, D=12, keymode='meter')
        bob[(m, kA)] = marginal(exact(w, rec)[0], (1,))
    cellB = (3 + 5 + 12 + 2, 3 + 3)
    dl = [(t, cellB, dd) for t in range(3) for dd in range(4)]
    r = bref.record_mixture([0.5, 0.5], [[0.2 + (0.1 if (t == 1 and dd == EAST) else 0.0) for (t, _c, dd) in dl], [0.2]*len(dl)])
    r = {(tuple(sorted(k for k, h in zip(dl, seq) if h)),): p for seq, p in r.items()}
    md = max(maxdiff(b_, r) for b_ in bob.values()); tvm = max(tv(a_, b_) for a_ in bob.values() for b_ in bob.values())
    row('N', 'floor-dominated burns (floor 0.2, sE 0.1): Bob\'s one-cell record vs reference, 3 Alice conditions (exact)', f'maxdiff={md:.1e}', f'<={EXACT_TOL}',
        verdict(md <= EXACT_TOL), f'{len(r)} records')
    row('N', 'floor-dominated burns: Bob\'s record, Alice detects early / late / never (exact)', f'max TV={tvm:.1e}', f'<={TH.I4_NOSIG_SHIFT}', verdict(tvm <= TH.I4_NOSIG_SHIFT))
    DATA['nosig_exact']['floor'] = dict(maxdiff=md, tv=tvm)
    ab = {}
    for (m, kA) in (('nodet', 2), ('det', 1)):
        w, rec = PS.two_arm_world(m, kA=kA, s=0.3, T=4, D=12)
        ab[(m, 'noupd')] = marginal(exact(w, rec, burn_update=False)[0], (1,))
        w, rec = PS.two_arm_world(m, kA=kA, s=0.3, T=4, D=12, keymode='meanshare')
        ab[(m, 'ms')] = marginal(exact(w, rec, source='meanshare')[0], (1,))
    tva = tv(ab[('nodet', 'noupd')], ab[('det', 'noupd')]); tvb = tv(ab[('nodet', 'ms')], ab[('det', 'ms')])
    row('ABL', 'burns without the amplitude update: Bob\'s record, Alice detects at tick 1 vs never (exact)', f'TV={tva:.3f}',
        f'fail if >={TH.I4_ABL_NOUPDATE_TV}', abl(tva >= TH.I4_ABL_NOUPDATE_TV))
    row('ABL', 'mean-share sourcing (gravity reads the shared average): Bob\'s reading, Alice detects vs never (exact)', f'TV={tvb:.3f}',
        f'fail if >={TH.I4_ABL_MEANSHARE_TV}', abl(tvb >= TH.I4_ABL_MEANSHARE_TV), 'signals faster than light')
    DATA['nosig_ablations'] = dict(noupdate_tv=tva, meanshare_tv=tvb)

    # sampled, longer, blur + kicks
    sc = dict(s=0.1, kernel=PLUS, kick=0.3, T=12, D=20, keymode='count')
    jobs = [((m, kA, True), 'two_arm_world', dict(mode=m, kA=kA, **sc), {}, TH.I4_N_SIG) for (m, kA) in (('nodet', 2), ('det', 2), ('det', 9))]
    jobs += [((m, kA, False), 'two_arm_world', dict(mode=m, kA=kA, **sc), dict(burn_update=False), TH.I4_N_SIG) for (m, kA) in (('nodet', 2), ('det', 2))]
    sm = sample_many(jobs, pool)
    cnt = {k: marginal(v, (1,)) for k, v in sm.items()}
    cref = bref.count_mixture([0.5, 0.5], [[0.1*g for g in PLUS.values()]*12, [0.0]*(5*12)])
    cref = {(k,): v for k, v in cref.items()}
    good = [k for k in cnt if k[2]]
    p, ncol = pooled_chi2([cnt[k] for k in good])
    zs = [pooled_z(cnt[k], cref)[0] for k in good]
    row('N', f'two far arms, blur kernel + kicks, 12 ticks: Bob\'s burn count, 3 Alice conditions x {TH.I4_N_SIG} (sampled)', f'chi2 p={p:.3f}',
        f'p>={NOSIG_P}', verdict(p >= NOSIG_P), f'{ncol} pooled bins')
    row('N', 'two far arms: Bob\'s burn count vs reference, each condition (sampled)', f'worst z={max(zs):.2f}', f'z<={SAMPLE_Z}', verdict(max(zs) <= SAMPLE_Z))
    pa, _ = pooled_chi2([cnt[('nodet', 2, False)], cnt[('det', 2, False)]])
    row('ABL', f'no amplitude update: Bob\'s burn count, Alice detects at tick 1 vs never, 2 x {TH.I4_N_SIG} (sampled)', f'chi2 p={pa:.1e}',
        f'fail if p<{NOSIG_P}', abl(pa < NOSIG_P))
    DATA['nosig_sampled'] = dict(chi2_p=p, z=zs, chi2_p_ablation=pa, counts={repr(k): {str(kk[0]): v for kk, v in c.items()} for k, c in cnt.items()})

    # ====================================================================== I  interference vs back-action
    PH = [0.3, PI/2, PI, 3*PI/2, 5.0]
    DATA['interference'] = {}
    for (s, E0) in ((0.3, 1.0), (0.15, 2.0), (0.5, 0.5)):
        K = 3
        draws = PS.arms_draws(K, s, E0)
        ex = {}
        worst = 0.0
        for phi in PH:
            w, rec = PS.arms_world(phi, K=K, s=s, E0=E0)
            ex[phi] = exact(w, rec)[0]
            worst = max(worst, maxdiff(ex[phi], interf_ref(draws, phi)))
        v_eng = vis(ex); v_ref = bref.visibility([(pu, pl) for _k, pu, pl in draws])
        rU = marginal(exact(*PS.arms_world(0.0, K=K, s=s, E0=E0, branch='U'))[0], (0,))
        rL = marginal(exact(*PS.arms_world(0.0, K=K, s=s, E0=E0, branch='L'))[0], (0,))
        dist = tv(rU, rL); bc = bref.bc_dist(rU, rL)
        tag = f's={s}, E={E0} (sE={s*E0:g})'
        row('I', f'arms told apart by direction, 3 ticks, {tag}: joint (record, detector) vs reference, 5 phases (exact)', f'maxdiff={worst:.1e}',
            f'<={EXACT_TOL}', verdict(worst <= EXACT_TOL))
        row('I', f'{tag}: fringe visibility vs predicted back-action (product of per-draw overlaps)', f'V={v_eng:.9f}, predicted {v_ref:.9f}',
            f'|dV|<={EXACT_TOL}', verdict(abs(v_eng - v_ref) <= EXACT_TOL and abs(v_eng - bc) <= EXACT_TOL), f'record overlap {bc:.9f}; D={dist:.4f}, D^2+V^2={dist*dist + v_eng*v_eng:.4f}')
        DATA['interference'][tag] = dict(maxdiff=worst, V=v_eng, V_ref=v_ref, D=dist, duality_ok=bool(dist*dist + v_eng*v_eng <= 1 + DUALITY_TOL))
    # floor-dominated burns ("regime G"): each click is nearly uninformative
    fl = {}
    for (b_, s, E0) in ((0.2, 0.1, 1.0), (0.2, 0.1, 2.0)):
        K = 3; draws = PS.arms_draws(K, s, E0, floor=b_); ex = {}; worst = 0.0
        for phi in PH:
            w, rec = PS.arms_world(phi, K=K, s=s, E0=E0, floor=b_)
            ex[phi] = exact(w, rec)[0]
            worst = max(worst, maxdiff(ex[phi], interf_ref(draws, phi)))
        v_eng = vis(ex); v_ref = bref.visibility([(pu, pl) for _k, pu, pl in draws]); fl[E0] = v_eng
        row('I', f'floor-dominated burns (floor {b_}, s={s}, E={E0}), arms told apart by direction, 3 ticks: joint vs reference (exact)',
            f'maxdiff={worst:.1e}; V={v_eng:.6f} (predicted {v_ref:.6f})', f'<={EXACT_TOL}', verdict(worst <= EXACT_TOL and abs(v_eng - v_ref) <= EXACT_TOL))
    ratio = math.log(fl[2.0])/math.log(fl[1.0])
    row('I', 'floor-dominated burns: fringe loss grows as energy squared (ln V at 2E / ln V at E)', f'{ratio:.3f}', 'near 4 (exactly 4 only for sE << floor)',
        verdict(3.0 < ratio < 4.5), 'with no floor the same ratio is 2 (loss linear in E)')
    DATA['interference']['floor'] = dict(V_E=fl[1.0], V_2E=fl[2.0], lnV_ratio=ratio)
    # blur kernel: arms closer than the blur lose less
    vb = {}
    for delta, ker, name in ((1, PLUS, 'blur kernel, arms 1 row apart'), (3, PLUS, 'blur kernel, arms 3 rows apart'), (1, POINT, 'one-cell kernel, arms 1 row apart')):
        s, E0 = 0.9, 1.0
        draws = PS.parallel_draws(delta, 2, s, E0, ker, window=(0, 0))
        ex = {}; worst = 0.0
        for phi in PH:
            w, rec = PS.parallel_world(phi, delta, 2, s=s, E0=E0, kernel=ker, window=(0, 0))
            ex[phi] = exact(w, rec)[0]
            worst = max(worst, maxdiff(ex[phi], interf_ref(draws, phi)))
        v_eng = vis(ex); v_ref = bref.visibility([(pu, pl) for _k, pu, pl in draws]); vb[name] = (v_eng, v_ref)
        row('I', f'parallel arms, {name}, one tick of burns (sE=0.9): joint vs reference, 5 phases (exact)', f'maxdiff={worst:.1e}; V={v_eng:.6f} (predicted {v_ref:.6f})',
            f'<={EXACT_TOL}', verdict(worst <= EXACT_TOL and abs(v_eng - v_ref) <= EXACT_TOL), f'{len(draws)} sites')
    near, far = vb['blur kernel, arms 1 row apart'][0], vb['blur kernel, arms 3 rows apart'][0]
    row('I', 'blurred update: arms inside the blur keep more fringe than arms outside it', f'V(1 row)={near:.6f} > V(3 rows)={far:.6f}',
        'V(near) > V(far), both = reference', verdict(near > far + 1e-6))
    DATA['interference']['blur'] = {k: dict(V=v[0], V_ref=v[1]) for k, v in vb.items()}
    # ablation: no update
    ex = {phi: exact(*PS.arms_world(phi, K=3, s=0.3), burn_update=False)[0] for phi in (PI/2, 3*PI/2)}
    v_abl = vis(ex)
    rU = marginal(exact(*PS.arms_world(0.0, K=3, s=0.3, branch='U'), burn_update=False)[0], (0,))
    rL = marginal(exact(*PS.arms_world(0.0, K=3, s=0.3, branch='L'), burn_update=False)[0], (0,))
    d_abl = tv(rU, rL); exc = d_abl**2 + v_abl**2 - 1
    row('ABL', 'no amplitude update, arms told apart by direction: fringes untouched while the record tells the arms apart', f'V={v_abl:.4f}, D={d_abl:.4f}, D^2+V^2-1={exc:.3f}',
        f'fail if >={ABLATION_FAIL}', abl(exc >= ABLATION_FAIL))
    DATA['interference']['ablation'] = dict(V=v_abl, D=d_abl)
    # sampled long parallel arms
    Kpar, s, E0 = 16, 0.12, 1.0
    jobs = [((delta, phi), 'parallel_world', dict(phi=phi, delta=delta, Kpar=Kpar, s=s, E0=E0, kernel=PLUS), {}, TH.I4_N_VIS)
            for delta in (1, 4) for phi in (PI/2, 3*PI/2)]
    sm = sample_many(jobs, pool)
    pts = {}
    for delta in (1, 4):
        pairs = [(pu, pl) for _k, pu, pl in PS.parallel_draws(delta, Kpar, s, E0, PLUS)]
        f = {}; worst = 0.0
        for phi in (PI/2, 3*PI/2):
            c = marginal(sm[(delta, phi)], (1,)); pr = bref.p_de(pairs, phi)
            z, n = pooled_z(c, {('DE',): pr, ('DN',): 1 - pr}); worst = max(worst, z); f[phi] = c.get(('DE',), 0)/n
        v = abs(f[3*PI/2] - f[PI/2]); sv = math.sqrt(sum(x*(1 - x)/TH.I4_N_VIS for x in f.values())); vr = bref.visibility(pairs)
        pts[delta] = dict(V=v, sV=sv, V_ref=vr, z=worst)
        row('I', f'parallel arms {delta} row(s) apart, blur kernel, {Kpar} ticks, sE={s*E0}: P(DE) at 2 phases x {TH.I4_N_VIS} (sampled)', f'worst z={worst:.2f}',
            f'z<={SAMPLE_Z}', verdict(worst <= SAMPLE_Z), f'V={v:.3f}+-{sv:.3f} (predicted {vr:.3f})')
    DATA['interference']['sampled'] = pts

    # ====================================================================== K  kicks deflect
    for (K, s, ker, kick, name) in ((4, 0.3, POINT, 0.5, 'one-cell kernel, 4 ticks, kick 0.5'), (2, 0.4, PLUS, 1.0, 'blur kernel, 2 ticks, kick 1')):
        w, rec = PS.straight_world(K, s=s, kernel=ker, kick=kick)
        d, n = exact(w, rec)
        r = pref.markov_records((4, 8), 0, K, s, 1.0, ker, kick)
        md = maxdiff(d, r)
        straight = sum(p for (recd, fin), p in d.items() if fin == (4 + K, 8, 0))
        row('K', f'kicks deflect, {name}: joint (record, final cell and direction) vs Markov reference (exact)', f'maxdiff={md:.1e}', f'<={EXACT_TOL}',
            verdict(md <= EXACT_TOL), f'{n} runs, {len(d)} outcomes; still on the straight line: {straight:.4f}')
        DATA.setdefault('kicks', {})[name] = dict(maxdiff=md, straight=straight)

    # ====================================================================== B  bosonic photons
    DATA['bosons'] = {}
    for (s, E0) in ((0.2, 1.0), (0.1, 3.0)):
        worst = 0.0; p11 = {}
        for phi in PH + [0.0, PI/4]:
            w, rec = PS.two_photon_world(phi, s=s, E0=E0)
            d, n = exact(w, rec, bosonic=True)
            r = pref.twomode_fock(phi, PS.two_photon_draws(s, E0))
            r = {(recd, nE, nN): p for (recd, nE, nN), p in r.items()}
            worst = max(worst, maxdiff(d, r)); p11[phi] = sum(p for k, p in d.items() if k[1] == 1 and k[2] == 1)
        v2 = abs(p11[0.0] - p11[PI/2])/(p11[0.0] + p11[PI/2]) if (p11[0.0] + p11[PI/2]) > 0 else float('nan')
        row('B', f'two bosonic photons, two arms, burns in the arms, s={s}, E={E0}: joint (record, counts) vs Fock reference, 7 phases (exact)',
            f'maxdiff={worst:.1e}', f'<={EXACT_TOL}', verdict(worst <= EXACT_TOL), f'coincidence fringe (period pi) visibility {v2:.4f}')
        DATA['bosons'][f's={s}, E={E0}'] = dict(maxdiff=worst, V2=v2)
    worst = 0.0; p11 = {}
    for phi in PH + [0.0]:
        w, rec = PS.two_photon_world(phi, burn=False)
        d, _ = exact(w, rec, bosonic=True)
        r = {(recd, nE, nN): p for (recd, nE, nN), p in pref.twomode_fock(phi, []).items()}
        worst = max(worst, maxdiff(d, r)); p11[phi] = sum(p for k, p in d.items() if k[1] == 1 and k[2] == 1)
    v2 = abs(p11[0.0] - p11[PI/2])/(p11[0.0] + p11[PI/2])
    row('B', 'same interferometer without burns (bosonic engine as it was): counts vs Fock reference, 6 phases (exact)', f'maxdiff={worst:.1e}', f'<={EXACT_TOL}',
        verdict(worst <= EXACT_TOL), f'coincidence fringe visibility {v2:.4f}')
    DATA['bosons']['no burns'] = dict(maxdiff=worst)

    pool.close(); pool.join()
    out = dict(rows=ROWS, data=DATA, runtime_s=time.time() - T0)
    json.dump(out, open(os.path.join(_paths4.ROOT, 'results', 'item4_tests.json'), 'w'), indent=1, default=float)
    good = sum(1 for r in ROWS if r['result'] in ('PASS', 'FAILS (as predicted)'))
    print(f'\n{good}/{len(ROWS)} rows as required.  runtime {time.time() - T0:.0f}s')
    open(os.path.join(_paths4.ROOT, 'results', 'timing.txt'), 'a').write(f"item4 run_photon_tests.py {time.time() - T0:.0f} s (wall, 2 cores)\n")


if __name__ == '__main__':
    main()
