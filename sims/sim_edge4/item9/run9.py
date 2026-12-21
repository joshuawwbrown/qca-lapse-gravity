"""Item 9 driver: Hong-Ou-Mandel regression, tritter, fermion mode, bosonic masses under burns, the two caps.
Every engine distribution is an exact enumeration over all resolution and burn outcomes; every reference comes from
reference9.py (dense wavefunction) and, where one exists, from the permanent / determinant closed form."""
import json
import math
import os
import sys
import time

import numpy as np

import _paths9
from engine import Engine, World, BeamSplitter, Mirror, ScriptChooser, enumerate_runs, E, N, W, S, STAT
from burn_engine import BurnEngine, BurnWorld
import setups
import burn_setups
from stat_engine import StatEngine, BosonBurnEngine, Tritter
import reference9 as ref

TH = _paths9.load_thresholds()
RES = os.path.join(_paths9.ROOT, 'results')
H_ = 0
OUT = []
DATA = {}
SQ2 = 1/math.sqrt(2)


def say(s=''):
    print(s)
    OUT.append(s)


def key_names(eng):
    if eng.inconsistent:
        return ('INCONSISTENT',)
    vals = []
    for (_t, name, o, _q) in eng.events:
        vals.extend([name.split(':')[1]]*(len(o) if isinstance(o, tuple) else int(o)))
    return tuple(sorted(vals))


def key_ticks(eng):
    if eng.inconsistent:
        return ('INCONSISTENT',)
    vals = []
    for (t, name, o, _q) in eng.events:
        vals.extend([(name.split(':')[1], t)]*(len(o) if isinstance(o, tuple) else int(o)))
    return tuple(sorted(vals))


def run(world, key=key_names, cls=StatEngine, **opts):
    engs = []

    def mk(ch):
        e = cls(world, ch, **opts)
        engs.append(e)
        return e
    dist, leaves = enumerate_runs(mk, key)
    worst = 0.0
    for e in engs:
        for (_t, _q, n2) in getattr(e, 'norm_log', ()):
            worst = max(worst, abs(n2 - 1.0))
    caplog = [c for e in engs for c in getattr(e, 'cap_log', ())]
    return dist, dict(leaves=leaves, norm_dev=worst, cap_log=caplog)


def maxdiff(d, r):
    return max(abs(d.get(k, 0.0) - r.get(k, 0.0)) for k in set(d) | set(r))


def fmt(d):
    return '{' + ', '.join(f"{'+'.join(map(str, k)) if k else 'nothing'}: {v:.6f}" for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))) + '}'


# ------------------------------------------------------------------ worlds
def hom_world(T, kind='photon', w=1, joint=False, fermi_dist=False):
    """Two packets meet at a splitter of transmission T at (6,6).  w = 2: each packet is in two successive time bins."""
    wd = World(12, 12, 40)
    if kind != 'photon':
        wd.identical_kinds = {kind}
    a = [(1 - k, 6, E, H_) for k in range(w)]
    b = [(6, 1 - k, N, H_) for k in range(w)]
    f = 1/math.sqrt(w)
    if joint or fermi_dist:
        terms = {}
        for la in a:
            for lb in b:
                terms[(la, lb)] = f*f
                if fermi_dist:
                    terms[(lb, la)] = -f*f
        wd.source(0, [kind, kind], terms)
    else:
        wd.source(0, [kind], {(la,): f for la in a})
        wd.source(0, [kind], {(lb,): f for lb in b})
    wd.put((6, 6), BeamSplitter(T, '/'))
    wd.detector((9, 6), 'P:DE')
    wd.detector((6, 9), 'P:DN')
    return wd


def tritter_world(n_in, fermi_dist=False, joint=False):
    """Fourier tritter at (6,6); inputs moving E, N, W; outputs to detectors PE (10,6), PN (6,10), PW (2,6)."""
    wd = World(13, 13, 40)
    labs = [(3, 6, E, H_), (6, 3, N, H_), (9, 6, W, H_)][:n_in]
    if fermi_dist:
        import itertools
        terms = {}
        for perm in itertools.permutations(range(n_in)):
            inv = sum(1 for i in range(n_in) for j in range(i + 1, n_in) if perm[i] > perm[j])
            terms[tuple(labs[i] for i in perm)] = (-1.0 if inv % 2 else 1.0)
        wd.source(0, ['photon']*n_in, terms)
    elif joint:
        wd.source(0, ['photon']*n_in, {tuple(labs): 1.0})
    else:
        for l in labs:
            wd.source(0, ['photon'], {(l,): 1.0})
    wd.put((6, 6), Tritter((E, N, W)))
    wd.detector((10, 6), 'P:PE')
    wd.detector((6, 10), 'P:PN')
    wd.detector((2, 6), 'P:PW')
    return wd


def mz_burn_world(T1, sm, boson=True):
    """Two massive packets ('atom', mass 1) meet at splitter 1 (4,2); arms: lower along row 2 (burning cell (7,2)),
    upper along column 4 (burning cell (4,5)); mirrors (10,2) and (4,8); splitter 2 (10,8), T = 0.5; detectors
    DE (13,8) and DN (10,11).  burn_b = 0, burn_s * mass = sm."""
    wd = BurnWorld(16, 14, 40, 0.0, sm)
    wd.massive('atom', 1.0)
    if boson:
        wd.identical_kinds = {'atom'}
    wd.mass_burn_cells = {(7, 2), (4, 5)}
    wd.source(0, ['atom'], {((2, 2, E, H_),): 1.0})
    wd.source(0, ['atom'], {((4, 0, N, H_),): 1.0})
    wd.put((4, 2), BeamSplitter(T1, '/'))
    wd.put((4, 8), Mirror('/'))
    wd.put((10, 2), Mirror('/'))
    wd.put((10, 8), BeamSplitter(0.5, '/'))
    wd.detector((13, 8), 'P:DE')
    wd.detector((10, 11), 'P:DN')
    return wd


def key_burn(eng):
    up = sum(1 for (_t, c, h) in eng.burns if h and c == (4, 5))
    low = sum(1 for (_t, c, h) in eng.burns if h and c == (7, 2))
    return (low, up) + key_names(eng)


def ref_mz_burn(T1, sm, stats):
    """modes 0 = lower arm (and input moving E, output DE-from-reflection ...), 1 = upper arm.  See mz_burn_world."""
    out = {}
    for hl in (0, 1):
        for hu in (0, 1):
            st = ref.State(2, [np.array([1, 0], complex), np.array([0, 1], complex)], stats)
            st.apply(ref.bs(T1))                       # E-in -> lower (t), upper (i r); N-in -> upper (t), lower (i r)
            st.burn(0, 0.0, sm, bool(hl)).burn(1, 0.0, sm, bool(hu))
            t = math.sqrt(0.5)
            U2 = np.array([[1j*t, t], [t, 1j*t]])      # rows DE, DN; columns lower (arrives moving N), upper (moving E)
            st.apply(U2)
            for k, p in st.dist(lambda idx: tuple(sorted('DE' if i == 0 else 'DN' for i in idx))).items():
                kk = (hl, hu) + k
                out[kk] = out.get(kk, 0.0) + p
    return {k: v for k, v in out.items() if v > 1e-15}


NAMES2 = {0: 'DE', 1: 'DN'}
NAMES3 = {0: 'PE', 1: 'PN', 2: 'PW'}


def ref_dist(U, ins, stats, names):
    m = U.shape[0]
    st = ref.State(m, [np.eye(m, dtype=complex)[i] for i in ins], stats).apply(U)
    return st.dist(lambda idx: tuple(sorted(names[i] for i in idx)))


def closed_dist(U, ins, stats, names):
    f = ref.perm_prob if stats == 'bose' else ref.det_prob
    out = {}
    for outs in ref.multisets(U.shape[0], len(ins)):
        p = f(U, ins, outs)
        if p > 1e-15:
            k = tuple(sorted(names[i] for i in outs))
            out[k] = out.get(k, 0.0) + p
    return out


def main():
    t0 = time.time()
    ok_all = True

    # ---------------------------------------------------------------- T9.0 regression
    say('== T9.0 regression: every new switch off -> the engine it extends ==')
    worst = 0.0
    for nm, (p2, dl) in {'same pol, same tick': (0, 0), 'orthogonal pol': (1, 0), 'delayed 2 ticks': (0, 2)}.items():
        for bos in (False, True):
            w, rec = setups.hom_world(p2, dl)
            d0, _ = enumerate_runs(lambda ch: Engine(w, ch, bosonic=bos), rec)
            d1, _ = enumerate_runs(lambda ch: StatEngine(w, ch, bosonic=bos), rec)
            worst = max(worst, maxdiff(d0, d1))
            if nm == 'same pol, same tick':
                DATA.setdefault('t90', {})[f'coinc_{"boson" if bos else "packets"}'] = d1.get(('DE', 'DN'), 0.0)
    wb = 0.0
    for bname, args in (('twosite_world', ('settle',)), ('epr_world', (True,))):
        w, rec = getattr(burn_setups, bname)(*args)
        d0, _ = enumerate_runs(lambda ch: BurnEngine(w, ch), lambda e: rec(e, None))
        d1, _ = enumerate_runs(lambda ch: BosonBurnEngine(w, ch), lambda e: rec(e, None))
        wb = max(wb, maxdiff(d0, d1))
    ok = worst <= TH.REGRESS_TOL and wb <= TH.REGRESS_TOL
    ok_all &= ok
    say(f"   StatEngine vs Engine, 3 HOM worlds x (packets, bosonic): largest difference {worst:.1e}; BosonBurnEngine vs BurnEngine, 2 round-D burn worlds: {wb:.1e} "
        f"(needed <= {TH.REGRESS_TOL:.0e}): {'PASS' if ok else 'FAIL'}")
    say(f"   HOM same pol same tick: coincidence {DATA['t90']['coinc_boson']:.6f} bosonic (reference 0), {DATA['t90']['coinc_packets']:.6f} distinguishable packets (0.5)")
    DATA['t90'].update(stat_vs_engine=worst, bosonburn_vs_burn=wb, ok=bool(ok))

    # ---------------------------------------------------------------- T9.1 HOM
    say('\n== T9.1 Hong-Ou-Mandel, bosons (occupation-number table, no cap) ==')
    DATA['t91'] = {}
    for T, pc in TH.T9_HOM.items():
        d, info = run(hom_world(T), stats='bose')
        r = ref_dist(ref.bs(T), [0, 1], 'bose', NAMES2)
        c = closed_dist(ref.bs(T), [0, 1], 'bose', NAMES2)
        md, mc = maxdiff(d, r), maxdiff(r, c)
        ok = md <= TH.EXACT_TOL and mc <= TH.EXACT_TOL and abs(d.get(('DE', 'DN'), 0.0) - pc) <= TH.EXACT_TOL and info['norm_dev'] <= TH.NORM_TOL
        ok_all &= ok
        say(f"   T = {T}: P(1,1) = {d.get(('DE', 'DN'), 0.0):.9f} (pre-registered {pc}); P(2,0) = {d.get(('DE', 'DE'), 0.0):.6f}, P(0,2) = {d.get(('DN', 'DN'), 0.0):.6f}; "
            f"engine vs wavefunction {md:.1e}, wavefunction vs permanent {mc:.1e}; |norm^2 - 1| <= {info['norm_dev']:.1e}: {'PASS' if ok else 'FAIL'}")
        DATA['t91'][str(T)] = dict(dist={'+'.join(k): v for k, v in d.items()}, maxdiff=md, perm_check=mc, norm_dev=info['norm_dev'], ok=bool(ok))

    # ---------------------------------------------------------------- T9.2 tritter
    say('\n== T9.2 tritter, bosons ==')
    U3 = ref.tritter()
    d, info = run(tritter_world(3), stats='bose')
    r = ref_dist(U3, [0, 1, 2], 'bose', NAMES3)
    c = closed_dist(U3, [0, 1, 2], 'bose', NAMES3)
    p111 = d.get(('PE', 'PN', 'PW'), 0.0)
    p300 = [d.get((n,)*3, 0.0) for n in ('PE', 'PN', 'PW')]
    p210 = sum(v for k, v in d.items() if len(set(k)) == 2)
    md, mc = maxdiff(d, r), maxdiff(r, c)
    ok = (md <= TH.EXACT_TOL and mc <= TH.EXACT_TOL and abs(p111 - TH.T9_TRITTER['111']) <= TH.EXACT_TOL and
          all(abs(x - TH.T9_TRITTER['300']) <= TH.EXACT_TOL for x in p300) and p210 <= TH.EXACT_TOL and info['norm_dev'] <= TH.NORM_TOL)
    ok_all &= ok
    say(f"   three in, one per input: one per port {p111:.9f} (1/3); all three in one port {p300[0]:.9f}, {p300[1]:.9f}, {p300[2]:.9f} (2/9 each); "
        f"all 2+1 patterns together {p210:.1e} (0); engine vs wavefunction {md:.1e}, vs permanent {mc:.1e}; |norm^2 - 1| <= {info['norm_dev']:.1e}: {'PASS' if ok else 'FAIL'}")
    DATA['t92'] = dict(p111=p111, p300=p300, p210=p210, maxdiff=md, perm_check=mc, ok=bool(ok))
    d, info = run(tritter_world(2), stats='bose')
    r = ref_dist(U3, [0, 1], 'bose', NAMES3)
    c = closed_dist(U3, [0, 1], 'bose', NAMES3)
    md, mc = maxdiff(d, r), maxdiff(r, c)
    ok = md <= TH.EXACT_TOL and mc <= TH.EXACT_TOL
    ok_all &= ok
    say(f"   two in (inputs 0, 1): {fmt(d)}; engine vs wavefunction {md:.1e}, vs permanent {mc:.1e}: {'PASS' if ok else 'FAIL'}")
    DATA['t92']['two_in'] = dict(dist={'+'.join(k): v for k, v in d.items()}, maxdiff=md, ok=bool(ok))

    # ---------------------------------------------------------------- T9.3 fermions
    say('\n== T9.3 fermion mode (sorted labels with the sign of the sorting permutation) ==')
    DATA['t93'] = {}
    cases = [(f'pair at a splitter, T = {T}', lambda T=T, **k: hom_world(T, **k), ref.bs(T), [0, 1], NAMES2, ('DE', 'DN'), TH.T9_FERMI_PAIR) for T in (0.5, 0.6)]
    cases.append(('three at the tritter', lambda **k: tritter_world(3, **k), U3, [0, 1, 2], NAMES3, ('PE', 'PN', 'PW'), TH.T9_FERMI_TRITTER3))
    cases.append(('two into tritter inputs 0, 1', lambda **k: tritter_world(2, **k), U3, [0, 1], NAMES3, ('PE', 'PN'), TH.T9_FERMI_TRITTER2))
    for nm, mk, U, ins, names, probe, pv in cases:
        d, info = run(mk(), stats='fermi')
        dj, _ = run(mk(joint=True), stats='fermi')
        da, _ = enumerate_runs(lambda ch: Engine(mk(fermi_dist=True), ch), key_names)
        r = ref_dist(U, ins, 'fermi', names)
        c = closed_dist(U, ins, 'fermi', names)
        md, mc, mj, ma = maxdiff(d, r), maxdiff(r, c), maxdiff(d, dj), maxdiff(d, da)
        ok = md <= TH.EXACT_TOL and mc <= TH.EXACT_TOL and mj <= TH.REGRESS_TOL and ma <= TH.REGRESS_TOL and abs(d.get(probe, 0.0) - pv) <= TH.EXACT_TOL and info['norm_dev'] <= TH.NORM_TOL
        ok_all &= ok
        say(f"   {nm}: {fmt(d)} (pre-registered P{probe} = {pv:.6f}); engine vs wavefunction {md:.1e}, vs determinant {mc:.1e}; "
            f"separate vs joint source {mj:.1e}; vs antisymmetrised distinguishable packets {ma:.1e}; |norm^2 - 1| <= {info['norm_dev']:.1e}: {'PASS' if ok else 'FAIL'}")
        DATA['t93'][nm] = dict(dist={'+'.join(k): v for k, v in d.items()}, maxdiff=md, det_check=mc, joint=mj, antisym=ma, ok=bool(ok))
    d, _ = run(hom_world(0.5, kind='photon'), stats='dist')
    say(f"   for contrast, distinguishable packets at T = 0.5: {fmt(d)}")

    # ---------------------------------------------------------------- T9.4 bosonic masses under burns
    say('\n== T9.4 identical massive bosons under burns (burn probability from the occupation number) ==')
    DATA['t94'] = {}
    sm = TH.T9_BURN_SM
    for T1 in (0.5, 0.6):
        d, info = run(mz_burn_world(T1, sm), key=key_burn, cls=BosonBurnEngine, stats='bose')
        r = ref_mz_burn(T1, sm, 'bose')
        md = maxdiff(d, r)
        nohit = sum(v for k, v in d.items() if k[0] == 0 and k[1] == 0)
        coinc = sum(v for k, v in d.items() if k[2:] == ('DE', 'DN'))
        dd, _ = run(mz_burn_world(T1, sm, boson=False), key=key_burn, cls=BosonBurnEngine, stats='dist')
        rd = ref_mz_burn(T1, sm, 'dist')
        mdd = maxdiff(dd, rd)
        coinc_d = sum(v for k, v in dd.items() if k[2:] == ('DE', 'DN'))
        d0, _ = run(mz_burn_world(T1, 0.0), key=key_burn, cls=BosonBurnEngine, stats='bose')
        coinc0 = sum(v for k, v in d0.items() if k[2:] == ('DE', 'DN'))
        ok = md <= TH.EXACT_TOL and mdd <= TH.EXACT_TOL and abs(coinc - coinc_d) >= TH.ABLATION_FAIL
        if T1 == 0.5:
            ok = ok and abs(nohit - TH.T9_BURN_NOHIT) <= TH.EXACT_TOL and abs(coinc - TH.T9_BURN_COINC) <= TH.EXACT_TOL
        ok_all &= ok
        pre = f" (pre-registered {TH.T9_BURN_NOHIT}, {TH.T9_BURN_COINC})" if T1 == 0.5 else ''
        say(f"   T1 = {T1}, s m = {sm}: P(no arm burn) = {nohit:.9f}, P(coincidence) = {coinc:.9f}{pre}; without burns {coinc0:.6f}; "
            f"engine vs Fock reference {md:.1e} over {len(r)} outcomes ({info['leaves']} leaves)")
        say(f"        ablation, distinguishable massive packets: coincidence {coinc_d:.6f} (its own reference: {mdd:.1e}); differs from bosons by {abs(coinc - coinc_d):.3f} "
            f"(needed >= {TH.ABLATION_FAIL}): {'PASS' if ok else 'FAIL'}")
        DATA['t94'][str(T1)] = dict(nohit=nohit, coinc=coinc, coinc_noburn=coinc0, maxdiff=md, coinc_dist=coinc_d, maxdiff_dist=mdd, ok=bool(ok))
    wd = mz_burn_world(0.5, sm)
    wd.sources = [(t, ['photon']*len(k), terms) for (t, k, terms) in wd.sources]      # the only kind round D treats as bosonic
    wd.mass = {'photon': 1.0}
    try:
        BurnEngine(wd, ScriptChooser([]), bosonic=True).run()
        msg = 'ran without complaint'
    except AssertionError as ex:
        msg = f'AssertionError "{ex}"'
    say(f'   round-D BurnEngine on the same world with bosonic packets: {msg}')
    DATA['t94']['round_D_engine'] = msg

    # ---------------------------------------------------------------- T9.5 caps
    say('\n== T9.5 the cap "one packet per mode" ==')
    DATA['t95'] = {}
    rows = []
    for T in (0.5, 0.6):
        r = ref_dist(ref.bs(T), [0, 1], 'bose', NAMES2)
        d, info = run(hom_world(T), stats='bose', cap='delete')
        surv = info['cap_log'][0][3] if info['cap_log'] else float('nan')
        if T == 0.6:
            okc = abs(d.get(('DE', 'DN'), 0.0) - TH.T9_CAP_DELETE_COINC_06) <= TH.EXACT_TOL and maxdiff(d, r) >= TH.ABLATION_FAIL
            say(f"   'delete', T = 0.6: coincidence {d.get(('DE', 'DN'), 0.0):.6f} (pre-registered {TH.T9_CAP_DELETE_COINC_06}; correct {r[('DE', 'DN')]:.2f}); surviving norm^2 {surv:.6f}: "
                f"{'fails as predicted' if okc else 'NOT as predicted'}")
        else:
            okc = d.get(('INCONSISTENT',), 0.0) >= 1 - 1e-12 and surv <= 1e-12
            say(f"   'delete', T = 0.5: surviving norm^2 {surv:.1e} (pre-registered {TH.T9_CAP_DELETE_NORM_05}); engine outcome {fmt(d)}: {'fails as predicted' if okc else 'NOT as predicted'}")
        ok_all &= okc
        DATA['t95'][f'delete_{T}'] = dict(dist={'+'.join(k): v for k, v in d.items()}, surviving_norm2=surv, as_predicted=bool(okc))
    # hold, w = 1
    for nm, wd, U, ins, names in ((f'HOM T = 0.5', hom_world(0.5), ref.bs(0.5), [0, 1], NAMES2), ('HOM T = 0.6', hom_world(0.6), ref.bs(0.6), [0, 1], NAMES2),
                                  ('tritter, three in', tritter_world(3), U3, [0, 1, 2], NAMES3)):
        d, info = run(wd, stats='bose', cap='hold')
        r = ref_dist(U, ins, 'bose', names)
        md = maxdiff(d, r)
        okc = md <= TH.EXACT_TOL and info['norm_dev'] <= TH.NORM_TOL
        ok_all &= okc
        say(f"   'hold', one-tick packets, {nm}: per-detector counts vs permanent {md:.1e}; |norm^2 - 1| <= {info['norm_dev']:.1e}: {'passes as predicted' if okc else 'NOT as predicted'}")
        DATA['t95'][f'hold_w1_{nm}'] = dict(maxdiff=md, norm_dev=info['norm_dev'], as_predicted=bool(okc))
    # w = 2 and 3: time-bin modes; reference over (port, bin)
    for wlen in (2, 3):
        for T in (0.5, 0.6):
            m = 2*wlen                                   # mode = 2*bin + port
            U = np.kron(np.eye(wlen), ref.bs(T))
            v1 = np.zeros(m, complex); v2 = np.zeros(m, complex)
            for k in range(wlen):
                v1[2*k] = 1/math.sqrt(wlen); v2[2*k + 1] = 1/math.sqrt(wlen)
            st = ref.State(m, [v1, v2], 'bose').apply(U)
            r_n = st.dist(lambda idx: tuple(sorted(NAMES2[i % 2] for i in idx)))
            wd = hom_world(T, w=wlen)
            tdet = {}
            dprobe, _ = run(hom_world(T, w=wlen), key=key_ticks, stats='bose')
            first = min(t for k in dprobe for (_n, t) in k)
            r_t = st.dist(lambda idx: tuple(sorted((NAMES2[i % 2], first + i//2) for i in idx)))
            md_t = maxdiff(dprobe, r_t)
            d0, i0 = run(wd, stats='bose')
            dh, ih = run(wd, stats='bose', cap='hold')
            md0, mdh = maxdiff(d0, r_n), maxdiff(dh, r_n)
            ok0 = md0 <= TH.EXACT_TOL and md_t <= TH.EXACT_TOL and i0['norm_dev'] <= TH.NORM_TOL
            okh = mdh >= TH.ABLATION_FAIL or ih['norm_dev'] >= TH.ABLATION_FAIL
            ok_all &= ok0 and okh
            say(f"   {wlen}-tick packets, T = {T}: cap off: counts vs permanent {md0:.1e}, with arrival ticks {md_t:.1e}, |norm^2 - 1| <= {i0['norm_dev']:.1e}: {'PASS' if ok0 else 'FAIL'};  "
                f"'hold': largest error in a count probability {mdh:.4f}, norm^2 before renormalising off by up to {ih['norm_dev']:.4f} (coincidence {dh.get(('DE', 'DN'), 0.0):.4f} vs {r_n.get(('DE', 'DN'), 0.0):.4f}): "
                f"{'fails as predicted' if okh else 'NOT as predicted'}")
            DATA['t95'][f'w{wlen}_T{T}'] = dict(off_maxdiff=md0, off_ticks_maxdiff=md_t, off_norm_dev=i0['norm_dev'], hold_maxdiff=mdh, hold_norm_dev=ih['norm_dev'],
                                               hold_coinc=dh.get(('DE', 'DN'), 0.0), ref_coinc=r_n.get(('DE', 'DN'), 0.0), ok_off=bool(ok0), hold_fails=bool(okh))
            rows.append((wlen, T, mdh, ih['norm_dev']))
        d2, i2 = run(hom_world(0.6, w=wlen), stats='bose', cap='delete')
        say(f"   {wlen}-tick packets, T = 0.6, 'delete': coincidence {d2.get(('DE', 'DN'), 0.0):.4f} (correct {r_n.get(('DE', 'DN'), 0.0):.4f})")
        DATA['t95'][f'w{wlen}_delete_0.6'] = d2.get(('DE', 'DN'), 0.0)

    DATA['pass'] = bool(ok_all)
    DATA['runtime_s'] = time.time() - t0
    say(f"\nITEM 9 overall: {'PASS' if ok_all else 'FAIL'}   (runtime {DATA['runtime_s']:.1f} s)")
    json.dump(DATA, open(os.path.join(RES, 'item9.json'), 'w'), indent=1, default=str)
    open(os.path.join(RES, 'item9.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
