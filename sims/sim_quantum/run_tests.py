"""Run every test and ablation in the plan.  Writes results/tests.json and prints a summary.
Usage: python3 run_tests.py            (~11 min on 2 idle cores; 20 min measured while sharing the cores)"""
import json
import math
import sys
import time

import reference as ref
from harness import (exact_many, sample_many, maxdiff, sample_check, corr, corr_sigma,
                     chi2_homog, pool)
from thresholds import EXACT_TOL, SAMPLE_Z, NOSIG_P, ABLATION_FAIL

PI = math.pi
PH17 = [k * 2 * PI / 16 for k in range(17)]
PH9 = [k * 2 * PI / 8 for k in range(9)]
CHSH = {'a': 0.0, "a'": PI / 4, 'b': PI / 8, "b'": 3 * PI / 8}
SETS = [('a', 'b'), ('a', "b'"), ("a'", 'b'), ("a'", "b'")]
N_BIG = 100_000
N_MED = 20_000

T0 = time.time()
ROWS = []      # summary rows
DATA = {}      # raw data for plots / report


def spec(builder, *args, opts=None, **kw):
    return dict(builder=builder, args=args, kwargs=kw, opts=opts or {})


def row(group, test, engine, reference, threshold, ok, note=''):
    ROWS.append(dict(group=group, test=test, engine=engine, reference=reference,
                     threshold=threshold, result=ok, note=note))
    print(f'[{time.time() - T0:7.1f}s] {group:9s} {test:55s} {ok:28s} eng={engine} ref={reference} {note}',
          flush=True)


def verdict(cond):
    return 'PASS' if cond else 'FAIL'


def abl_verdict(fails):
    return 'FAILS (as predicted)' if fails else 'does NOT fail'


def S_of(E):
    return E[0] - E[1] + E[2] + E[3]


def strkeys(d):
    return {repr(k): v for k, v in d.items()}


def vis(pde0, pdepi):
    return abs(pde0 - pdepi) / (pde0 + pdepi) if (pde0 + pdepi) > 0 else 0.0


def pcond(dist, first, cond_idx=None, cond_val=None):
    """P(key[0]==first | key[cond_idx]==cond_val)."""
    num = den = 0.0
    for k, p in dist.items():
        if cond_idx is not None and k[cond_idx] != cond_val:
            continue
        den += p
        if k[0] == first:
            num += p
    return num / den if den > 0 else float('nan')


def clean(o):
    """JSON-safe copy: tuple dict keys -> repr strings, tuples -> lists, other -> repr."""
    if isinstance(o, dict):
        return {(k if isinstance(k, (str, int, float, bool)) or k is None else repr(k)): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return repr(o)


def main():
    P = pool()
    # ================================================================ T1 beam splitter
    ex = exact_many([(T, spec('bs_world', T)) for T in (0.5, 0.9)], P)
    sm = sample_many([(T, spec('bs_world', T), N_BIG) for T in (0.5, 0.9)], P)
    DATA['t1'] = {}
    for T in (0.5, 0.9):
        r = ref.beam_splitter(T)
        md = maxdiff(ex[T][0], r)
        row('T1', f'beam splitter T={T} exact', f'P(T)={ex[T][0].get(("T",), 0):.12f}',
            f'{r[("T",)]:.12f}', f'maxdiff<={EXACT_TOL}', verdict(md <= EXACT_TOL), f'maxdiff={md:.1e}')
        z, n = sample_check(sm[T], r)
        row('T1', f'beam splitter T={T} sampled N={n}', f'f(T)={sm[T][("T",)] / n:.4f}', f'{r[("T",)]:.4f}',
            f'z<={SAMPLE_Z}', verdict(z <= SAMPLE_Z), f'worst z={z:.2f}')
        DATA['t1'][T] = dict(counts=strkeys(sm[T]), ref=strkeys(r), cost=ex[T][1])

    # ================================================================ T2a MZ fringes
    ex = exact_many([(phi, spec('mz_world', phi)) for phi in PH17], P)
    sm = sample_many([(phi, spec('mz_world', phi), N_MED) for phi in PH17], P)
    worst_md, worst_z = 0, 0
    fr = []
    for phi in PH17:
        r = ref.mach_zehnder(phi)
        worst_md = max(worst_md, maxdiff(ex[phi][0], r))
        z, n = sample_check(sm[phi], r)
        worst_z = max(worst_z, z)
        fr.append((phi, ex[phi][0].get(('DE',), 0), sm[phi][('DE',)] / n, r.get(('DE',), 0)))
    DATA['t2_fringe'] = fr
    row('T2', 'MZ phase sweep (17 phases) exact P(DE)=cos^2(phi/2)', f'maxdiff={worst_md:.1e}', 'cos^2',
        f'<={EXACT_TOL}', verdict(worst_md <= EXACT_TOL))
    row('T2', f'MZ phase sweep sampled N={N_MED}/phase', f'worst z={worst_z:.2f}', '-', f'z<={SAMPLE_Z}',
        verdict(worst_z <= SAMPLE_Z))
    V0 = vis(fr[0][1], fr[8][1])
    row('T2', 'MZ visibility, no marker (exact)', f'{V0:.12f}', '1', f'|dV|<={EXACT_TOL}',
        verdict(abs(V0 - 1) <= EXACT_TOL))

    # ================================================================ T2b which-path markers
    chis = [0, PI / 8, PI / 4, 3 * PI / 8, PI / 2]
    ex = exact_many([((c, phi), spec('mz_world', phi, chis=(c,))) for c in chis for phi in PH9], P)
    sm = sample_many([((c, phi), spec('mz_world', phi, chis=(c,)), N_MED) for c in chis for phi in (0.0, PI)], P)
    DATA['t2_marker'] = {}
    for c in chis:
        md = max(maxdiff(ex[(c, phi)][0], ref.mach_zehnder(phi, (c,))) for phi in PH9)
        Ve = vis(ex[(c, 0.0)][0].get(('DE',), 0), ex[(c, PI)][0].get(('DE',), 0))
        Vr = vis(ref.mach_zehnder(0, (c,)).get(('DE',), 0), ref.mach_zehnder(PI, (c,)).get(('DE',), 0))
        n0, npi = sum(sm[(c, 0.0)].values()), sum(sm[(c, PI)].values())
        f0, fpi = sm[(c, 0.0)][('DE',)] / n0, sm[(c, PI)][('DE',)] / npi
        Vs = f0 - fpi
        sVs = math.sqrt(f0 * (1 - f0) / n0 + fpi * (1 - fpi) / npi)
        DATA['t2_marker'][c] = dict(curve=[(phi, ex[(c, phi)][0].get(('DE',), 0)) for phi in PH9],
                                    V_exact=Ve, V_ref=Vr, V_samp=Vs, sV=sVs)
        lab = 'full' if abs(c - PI / 2) < 1e-12 else ('none' if c == 0 else 'partial')
        row('T2', f'which-path marker chi={c / PI:.3f}pi ({lab}) V exact',
            f'V={Ve:.10f}', f'cos(chi)={math.cos(c):.10f} (ref {Vr:.10f})', f'|dV|,maxdiff<={EXACT_TOL}',
            verdict(abs(Ve - Vr) <= EXACT_TOL and md <= EXACT_TOL and abs(Vr - abs(math.cos(c))) < 1e-9),
            f'fringe maxdiff={md:.1e}')
        row('T2', f'which-path marker chi={c / PI:.3f}pi V sampled', f'{Vs:.4f}+-{sVs:.4f}', f'{Vr:.4f}',
            f'|dV|<={SAMPLE_Z}sigma', verdict(abs(Vs - Vr) <= SAMPLE_Z * sVs + 1e-12))

    # ================================================================ T2c quantum eraser
    cfgs = [('diag', PI / 4, 8), ('diag-delayed', PI / 4, 20), ('Z', 0.0, 8), ('Z-delayed', 0.0, 20)]
    ex = exact_many([((nm, phi), spec('mz_world', phi, chis=(PI / 2,), readout=b, release_tick=rt))
                     for nm, b, rt in cfgs for phi in PH9], P)
    sm = sample_many([((nm, phi), spec('mz_world', phi, chis=(PI / 2,), readout=b, release_tick=rt), N_MED)
                      for nm, b, rt in cfgs for phi in (0.0, PI)], P)
    DATA['t2_eraser'] = {}
    for nm, b, rt in cfgs:
        md = max(maxdiff(ex[(nm, phi)][0], ref.mach_zehnder(phi, (PI / 2,), readout=b)) for phi in PH9)
        out = {}
        for m in ('m+', 'm-'):
            curve = [(phi, pcond(ex[(nm, phi)][0], 'DE', 1, m)) for phi in PH9]
            Ve = vis(curve[0][1], curve[4][1])
            rc0 = pcond(ref.mach_zehnder(0, (PI / 2,), readout=b), 'DE', 1, m)
            rcp = pcond(ref.mach_zehnder(PI, (PI / 2,), readout=b), 'DE', 1, m)
            Vr = vis(rc0, rcp)
            s0, sp = sm[(nm, 0.0)], sm[(nm, PI)]
            n0 = sum(v for k, v in s0.items() if k[1] == m)
            npi = sum(v for k, v in sp.items() if k[1] == m)
            f0 = s0[('DE', m)] / n0
            fp = sp[('DE', m)] / npi
            Vs = abs(f0 - fp)
            sVs = math.sqrt(f0 * (1 - f0) / n0 + fp * (1 - fp) / npi)
            out[m] = dict(curve=curve, V=Ve, Vr=Vr, Vs=Vs, sVs=sVs)
            row('T2', f'eraser {nm} readout, cond. on {m}: V', f'exact {Ve:.10f} / samp {Vs:.4f}+-{sVs:.4f}',
                f'{Vr:.4f}', f'exact<={EXACT_TOL}; samp<={SAMPLE_Z}sig',
                verdict(abs(Ve - Vr) <= EXACT_TOL and md <= EXACT_TOL and abs(Vs - Vr) <= SAMPLE_Z * sVs + 1e-9),
                f'joint maxdiff={md:.1e}')
        DATA['t2_eraser'][nm] = out

    # ================================================================ T2d decoherence by n weak markers
    chi = PI / 6
    ex = exact_many([((n, phi), spec('mz_world', phi, chis=(chi,) * n)) for n in range(5) for phi in (0.0, PI)], P)
    DATA['t2_decoh'] = []
    for n in range(5):
        Ve = vis(ex[(n, 0.0)][0].get(('DE',), 0), ex[(n, PI)][0].get(('DE',), 0))
        md = max(maxdiff(ex[(n, phi)][0], ref.mach_zehnder(phi, (chi,) * n)) for phi in (0.0, PI))
        DATA['t2_decoh'].append((n, Ve, math.cos(chi) ** n))
        row('T2', f'decoherence: {n} weak markers chi=pi/6, V', f'{Ve:.10f}', f'cos^n={math.cos(chi) ** n:.10f}',
            f'<={EXACT_TOL}', verdict(abs(Ve - math.cos(chi) ** n) <= EXACT_TOL and md <= EXACT_TOL))

    # ================================================================ T3 CHSH
    timings = {'A-first(2,6)': (2, 6, None), 'B-first(6,2)': (6, 2, None),
               'equal(4,4) order AB': (4, 4, None), 'equal(4,4) order BA': (4, 4, 'BA')}
    ex = exact_many([((tn, s), spec('bell_world', CHSH[s[0]], ('pol', CHSH[s[1]]), kA, kB, order=o))
                     for tn, (kA, kB, o) in timings.items() for s in SETS], P)
    sm = sample_many([((tn, s), spec('bell_world', CHSH[s[0]], ('pol', CHSH[s[1]]), kA, kB, order=o), N_BIG)
                      for tn, (kA, kB, o) in timings.items() for s in SETS], P)
    DATA['t3'] = {}
    base = None
    for tn in timings:
        Ee = [corr(ex[(tn, s)][0]) for s in SETS]
        Es = [corr(sm[(tn, s)]) for s in SETS]
        sS = math.sqrt(sum(corr_sigma(sm[(tn, s)]) ** 2 for s in SETS))
        Er = [ref.E_corr(ref.bell(CHSH[s[0]], CHSH[s[1]])) for s in SETS]
        md = max(maxdiff(ex[(tn, s)][0], ref.bell(CHSH[s[0]], CHSH[s[1]])) for s in SETS)
        zs = max(sample_check(sm[(tn, s)], ref.bell(CHSH[s[0]], CHSH[s[1]]))[0] for s in SETS)
        Se, Ss, Sr = S_of(Ee), S_of(Es), S_of(Er)
        DATA['t3'][tn] = dict(E_exact=Ee, E_samp=Es, E_ref=Er, S_exact=Se, S_samp=Ss, sS=sS,
                              cost=ex[(tn, SETS[0])][1])
        row('T3', f'CHSH {tn} exact', f'S={Se:.12f}', f'2sqrt2={Sr:.12f}', f'|dS|,maxdiff<={EXACT_TOL}',
            verdict(abs(Se - Sr) <= EXACT_TOL and md <= EXACT_TOL), f'maxdiff={md:.1e}')
        row('T3', f'CHSH {tn} sampled 4x{N_BIG}', f'S={Ss:.4f}+-{sS:.4f}', f'{Sr:.4f}',
            f'|dS|<={SAMPLE_Z}sig, S-4sig>2, z<={SAMPLE_Z}',
            verdict(abs(Ss - Sr) <= SAMPLE_Z * sS and Ss - SAMPLE_Z * sS > 2 and zs <= SAMPLE_Z),
            f'worst outcome z={zs:.2f}')
        if base is None:
            base = tn
    # order independence (exact)
    mdo = max(maxdiff(ex[(tn, s)][0], ex[(base, s)][0]) for tn in timings for s in SETS)
    row('T3', 'joint dist. independent of resolution order/timing (exact)', f'max diff={mdo:.1e}', '0',
        f'<={EXACT_TOL}', verdict(mdo <= EXACT_TOL))

    # ================================================================ T3b no-signalling
    bobcfgs = {'pol b=pi/8': (('pol', PI / 8), {'A-first': 2, 'B-first': 6, 'equal': 4}, 4),
               "pol b'=3pi/8": (('pol', 3 * PI / 8), {'A-first': 2, 'B-first': 6, 'equal': 4}, 4),
               'Bob MZ phi=1.0': (('mz', 1.0), {'A-first': 4, 'B-first': 9, 'equal': 8}, 2)}
    conds = {}
    for bn, (bob, tim, kB) in bobcfgs.items():
        for tname, kA in tim.items():
            for an in ('a', "a'"):
                conds[(bn, f'{an} {tname}')] = spec('bell_world', CHSH[an], bob, kA, kB)
        conds[(bn, 'none')] = spec('bell_world', 0.0, bob, 4, kB, alice=False)
    ex = exact_many(list(conds.items()), P)
    sm = sample_many([(k, s, N_BIG) for k, s in conds.items()], P)
    DATA['t3_nosig'] = {}
    for bn in bobcfgs:
        keys = [k for k in conds if k[0] == bn]
        bm_ex = {}
        tabs = []
        for k in keys:
            d = ex[k][0]
            m = {}
            for kk, p in d.items():
                m[kk[1]] = m.get(kk[1], 0) + p
            bm_ex[k[1]] = m
            c = {}
            for kk, v in sm[k].items():
                c[kk[1]] = c.get(kk[1], 0) + v
            tabs.append(c)
        refm = {}
        for kk, p in ref.bell(0, *(((None, 1.0) if 'MZ' in bn else (bobcfgs[bn][0][1], None)))).items():
            refm[kk[1]] = refm.get(kk[1], 0) + p
        dP = max(abs(m.get(o, 0) - bm_ex['none'].get(o, 0)) for m in bm_ex.values() for o in refm)
        dR = max(abs(m.get(o, 0) - refm[o]) for m in bm_ex.values() for o in refm)
        pv = chi2_homog([__import__('collections').Counter(t) for t in tabs])
        DATA['t3_nosig'][bn] = dict(exact=bm_ex, sampled={k[1]: t for k, t in zip(keys, tabs)}, p=pv)
        row('T3b', f'no-signalling, Bob {bn}: exact over {len(keys)} Alice conds', f'max dP_Bob={dP:.1e}',
            f'0 (Bob vs ref {dR:.1e})', f'<={EXACT_TOL}', verdict(dP <= EXACT_TOL and dR <= EXACT_TOL))
        row('T3b', f'no-signalling, Bob {bn}: sampled {len(keys)}x{N_BIG}', f'chi2 p={pv:.3f}', '-',
            f'p>={NOSIG_P}', verdict(pv >= NOSIG_P))

    # ================================================================ T4 GHZ
    import itertools
    orders = list(itertools.permutations((2, 5, 8))) + [(5, 5, 5)]
    gset = ['xxx', 'xyy', 'yxy', 'yyx']
    ex = exact_many([((o, g), spec('ghz_world', g, o)) for o in orders for g in gset], P)
    sm = sample_many([((o, g), spec('ghz_world', g, o), N_MED) for o in orders for g in gset], P)
    DATA['t4'] = {}

    def E3(d):
        tot = sum(d.values())
        return sum(p * (1 if k.count('-') % 2 == 0 else -1) for k, p in d.items()
                   if 'none' not in k and 'multi' not in k) / tot
    for o in orders:
        Me = E3(ex[(o, 'xxx')][0]) - sum(E3(ex[(o, g)][0]) for g in gset[1:])
        Ms = E3(sm[(o, 'xxx')]) - sum(E3(sm[(o, g)]) for g in gset[1:])
        sM = math.sqrt(sum((1 - E3(sm[(o, g)]) ** 2) / sum(sm[(o, g)].values()) for g in gset))
        md = max(maxdiff(ex[(o, g)][0], ref.ghz(g)) for g in gset)
        first = 'all equal' if len(set(o)) == 1 else '>'.join(str(1 + i) for i in sorted(range(3), key=lambda i: o[i]))
        DATA['t4'][str(o)] = dict(M_exact=Me, M_samp=Ms, sM=sM, order=first)
        row('T4', f'GHZ Mermin, resolution order {first} {o}', f'exact {Me:.10f} / samp {Ms:.4f}+-{sM:.4f}',
            '4', f'exact<={EXACT_TOL}; samp<=4sig, M-4sig>2',
            verdict(abs(Me - 4) <= EXACT_TOL and md <= EXACT_TOL and abs(Ms - 4) <= SAMPLE_Z * sM
                    and Ms - SAMPLE_Z * sM > 2), f'maxdiff={md:.1e}')

    # ================================================================ T5 nested interferometer
    th = PI / 2
    ex = exact_many([(phi, spec('nested_world', phi, th)) for phi in PH9], P)
    sm = sample_many([(phi, spec('nested_world', phi, th), N_MED) for phi in (0.0, PI)], P)
    md = max(maxdiff(ex[phi][0], ref.nested(phi, th)) for phi in PH9)
    zs = max(sample_check(sm[phi], ref.nested(phi, th))[0] for phi in (0.0, PI))
    DATA['t5'] = dict(proper=[(phi, ex[phi][0]) for phi in PH9], ref=[(phi, ref.nested(phi, th)) for phi in PH9])
    row('T5', 'nested interferometer (theta=pi/2, 9 outer phases) exact', f'maxdiff={md:.1e}', '-',
        f'<={EXACT_TOL}', verdict(md <= EXACT_TOL))
    row('T5', f'nested interferometer sampled N={N_MED} x2', f'worst z={zs:.2f}', '-', f'z<={SAMPLE_Z}',
        verdict(zs <= SAMPLE_Z))

    # ================================================================ T6 unequal arms
    ex = exact_many([(phi, spec('mz_world', phi, delta=4)) for phi in PH9], P)
    sm = sample_many([(phi, spec('mz_world', phi, delta=4), N_MED) for phi in (0.0, PI)], P)
    md = max(maxdiff(ex[phi][0], ref.mz_unequal(phi, 4)) for phi in PH9)
    zs = max(sample_check(sm[phi], ref.mz_unequal(phi, 4))[0] for phi in (0.0, PI))
    Ve = vis(ex[0.0][0].get(('DE',), 0), ex[PI][0].get(('DE',), 0))
    DATA['t6'] = dict(V=Ve)
    row('T6', 'unequal arms (delta=4 ticks): V, exact', f'V={Ve:.2e}, maxdiff={md:.1e}',
        'V=0 (time-bin modes)', f'<={EXACT_TOL}', verdict(md <= EXACT_TOL))
    row('T6', f'unequal arms sampled N={N_MED} x2', f'worst z={zs:.2f}', '-', f'z<={SAMPLE_Z}', verdict(zs <= SAMPLE_Z))

    # ================================================================ T7 Hong-Ou-Mandel
    homc = {'same pol, same tick': (0, 0), 'orthogonal pol': (1, 0), 'delayed 2 ticks': (0, 2)}
    jobs = []
    for nm, (p2, dl) in homc.items():
        for bos in (False, True):
            jobs.append(((nm, bos), spec('hom_world', p2, dl, opts=dict(bosonic=bos))))
    ex = exact_many(jobs, P)
    sm = sample_many([(k, s, N_MED) for k, s in jobs], P)
    DATA['t7'] = {}
    for nm, (p2, dl) in homc.items():
        r = ref.hom(True, p2, bool(dl))
        for bos in (False, True):
            d = ex[(nm, bos)][0]
            md = maxdiff(d, r)
            co = d.get(('DE', 'DN'), 0)
            z, n = sample_check(sm[(nm, bos)], r)
            cs = sm[(nm, bos)][('DE', 'DN')] / n
            DATA['t7'][f'{nm}|{"boson" if bos else "packets"}'] = dict(coinc_exact=co, coinc_samp=cs,
                                                                          coinc_ref=r.get(('DE', 'DN'), 0))
            lab = 'bosonic extension' if bos else 'distinguishable packets (design as specified)'
            if not bos and nm == 'same pol, same tick':
                row('T7', f'HOM {nm}: {lab}', f'P(coinc)={co:.6f} (samp {cs:.4f})', f'{r.get(("DE", "DN"), 0):.6f}',
                    f'expected fail if dev>={ABLATION_FAIL}', 'FAIL (expected)' if md >= ABLATION_FAIL else 'unexpected PASS',
                    f'maxdiff={md:.3f}')
            else:
                row('T7', f'HOM {nm}: {lab}', f'P(coinc)={co:.6f} (samp {cs:.4f})', f'{r.get(("DE", "DN"), 0):.6f}',
                    f'exact<={EXACT_TOL}; z<={SAMPLE_Z}', verdict(md <= EXACT_TOL and z <= SAMPLE_Z),
                    f'maxdiff={md:.1e} z={z:.2f}')

    # ================================================================ T8 entanglement swapping
    ex = exact_many([(s, spec('swap_world', CHSH[s[0]], CHSH[s[1]], 'gate')) for s in SETS], P)
    sm = sample_many([(s, spec('swap_world', CHSH[s[0]], CHSH[s[1]], 'gate'), N_MED) for s in SETS], P)
    md = max(maxdiff(ex[s][0], ref.swap_gate(CHSH[s[0]], CHSH[s[1]])) for s in SETS)
    zs = max(sample_check(sm[s], ref.swap_gate(CHSH[s[0]], CHSH[s[1]]))[0] for s in SETS)
    DATA['t8'] = {}

    def condS(dists, cls):
        Es = []
        for s in SETS:
            d = {k: p for k, p in dists[s].items() if (k[1], k[2]) == cls}
            Es.append(corr(d, 0, 3))
        return max(abs(sum(sg * e for sg, e in zip(sgn, Es)))
                   for sgn in ((-1, 1, 1, 1), (1, -1, 1, 1), (1, 1, -1, 1), (1, 1, 1, -1)))
    classes = {('H', 'H'): 'Phi+', ('V', 'H'): 'Phi-', ('H', 'V'): 'Psi+', ('V', 'V'): 'Psi-'}
    Sx = {classes[c]: condS({s: ex[s][0] for s in SETS}, c) for c in classes}
    Ssm = {classes[c]: condS({s: sm[s] for s in SETS}, c) for c in classes}
    DATA['t8']['gate'] = dict(S_exact=Sx, S_samp=Ssm)
    row('T8', 'entanglement swapping (CNOT-cell BSM) exact, 4 settings', f'maxdiff={md:.1e}; S|class={Sx}',
        '2sqrt2 per class', f'<={EXACT_TOL}', verdict(md <= EXACT_TOL and all(abs(v - 2 * math.sqrt(2)) < 1e-9 for v in Sx.values())))
    row('T8', f'entanglement swapping (CNOT-cell) sampled 4x{N_MED}',
        f'worst z={zs:.2f}; S|class=' + ','.join(f'{k}:{v:.3f}' for k, v in Ssm.items()), '-', f'z<={SAMPLE_Z}',
        verdict(zs <= SAMPLE_Z))
    jobs = [((s, bos), spec('swap_world', CHSH[s[0]], CHSH[s[1]], 'linear', opts=dict(bosonic=bos)))
            for s in SETS for bos in (False, True)]
    ex = exact_many(jobs, P)
    for bos in (False, True):
        md = max(maxdiff(ex[(s, bos)][0], ref.swap_linear(CHSH[s[0]], CHSH[s[1]], True)) for s in SETS)
        # conditional S on the psi- signature (one click per output port, orthogonal pols)
        sig = lambda b: b in (('EH', 'NV'), ('EV', 'NH'))
        Es = []
        for s in SETS:
            d = {k: p for k, p in ex[(s, bos)][0].items() if sig(k[1])}
            dd = {}
            for k, p in d.items():
                dd[(k[0], k[2])] = dd.get((k[0], k[2]), 0) + p
            Es.append(corr(dd))
        Sl = max(abs(sum(sg * e for sg, e in zip(sgn, Es)))
                 for sgn in ((-1, 1, 1, 1), (1, -1, 1, 1), (1, 1, -1, 1), (1, 1, 1, -1)))
        DATA['t8']['linear_' + ('boson' if bos else 'packets')] = dict(maxdiff=md, S_psi_minus=Sl)
        if bos:
            row('T8', 'entanglement swapping, linear-optics BSM, bosonic ext. exact', f'maxdiff={md:.1e}; S|psi-={Sl:.6f}',
                '2sqrt2', f'<={EXACT_TOL}', verdict(md <= EXACT_TOL))
        else:
            row('T8', 'entanglement swapping, linear-optics BSM, distinguishable packets',
                f'maxdiff={md:.3f}; S|psi-={Sl:.6f}', '2sqrt2', f'expected fail if dev>={ABLATION_FAIL}',
                'FAIL (expected)' if md >= ABLATION_FAIL else 'unexpected PASS')

    # ================================================================ ABLATIONS
    ab = {}
    # A1 no board
    jobs = [('bs', spec('bs_world', 0.5, opts=dict(resolver='noboard')))]
    for tn, (kA, kB) in (('A-first', (2, 6)), ('equal', (4, 4))):
        for s in SETS:
            jobs.append(((tn, s), spec('bell_world', CHSH[s[0]], ('pol', CHSH[s[1]]), kA, kB, opts=dict(resolver='noboard'))))
    ex = exact_many(jobs, P)
    d = ex['bs'][0]
    md = maxdiff(d, ref.beam_splitter(0.5))
    ab['noboard_bs'] = strkeys(d)
    row('ABL', 'no board: 50/50 splitter', f'P(double click)={d.get(("multi",), 0):.3f}, P(none)={d.get(("none",), 0):.3f}',
        '0, 0', f'fail if dev>={ABLATION_FAIL}', abl_verdict(md >= ABLATION_FAIL), f'maxdiff={md:.3f}')
    for tn in ('A-first', 'equal'):
        S = S_of([corr(ex[(tn, s)][0]) for s in SETS])
        ab[f'noboard_chsh_{tn}'] = S
        row('ABL', f'no board: CHSH {tn}', f'S={S:.4f}', '2.8284', 'fail if S<=2', abl_verdict(S <= 2))
    # A2 per-packet scalars
    jobs = [((tn, s), spec('bell_world', CHSH[s[0]], ('pol', CHSH[s[1]]), kA, kB, opts=dict(packet_scalars=True)))
            for tn, (kA, kB) in (('A-first', (2, 6)), ('equal', (4, 4))) for s in SETS]
    jobs += [(('ghz', g), spec('ghz_world', g, (2, 5, 8), opts=dict(packet_scalars=True))) for g in gset]
    ex = exact_many(jobs, P)
    for tn in ('A-first', 'equal'):
        S = S_of([corr(ex[(tn, s)][0]) for s in SETS])
        ab[f'scalars_chsh_{tn}'] = S
        row('ABL', f'per-packet scalars: CHSH {tn}', f'S={S:.4f}', '2.8284', 'fail if S<=2', abl_verdict(S <= 2))
    M = E3(ex[('ghz', 'xxx')][0]) - sum(E3(ex[('ghz', g)][0]) for g in gset[1:])
    ab['scalars_ghz'] = M
    row('ABL', 'per-packet scalars: GHZ Mermin', f'M={M:.4f}', '4', 'fail if M<=2', abl_verdict(M <= 2))
    # A3 literal resolver
    jobs = [(('nested', phi), spec('nested_world', phi, th, opts=dict(resolver='literal'))) for phi in PH9]
    jobs += [(('mz', phi), spec('mz_world', phi, opts=dict(resolver='literal'))) for phi in PH9]
    jobs += [(('nosig', an), spec('bell_world', CHSH[an], ('mz', 1.0), 4, 2, opts=dict(resolver='literal'))) for an in ('a', "a'")]
    jobs += [(('nosig', 'none'), spec('bell_world', 0.0, ('mz', 1.0), 4, 2, alice=False, opts=dict(resolver='literal')))]
    jobs += [(('chsh', s), spec('bell_world', CHSH[s[0]], ('pol', CHSH[s[1]]), 2, 6, opts=dict(resolver='literal'))) for s in SETS]
    ex = exact_many(jobs, P)
    md = max(maxdiff(ex[('nested', phi)][0], ref.nested(phi, th)) for phi in PH9)
    ab['literal_nested'] = [(phi, ex[('nested', phi)][0]) for phi in PH9]
    row('ABL', 'literal resolver: nested interferometer', f'maxdiff={md:.3f}', '0', f'fail if dev>={ABLATION_FAIL}',
        abl_verdict(md >= ABLATION_FAIL))
    md = max(maxdiff(ex[('mz', phi)][0], ref.mach_zehnder(phi)) for phi in PH9)
    row('ABL', 'literal resolver: plain MZ (control; should still pass)', f'maxdiff={md:.1e}', '0', f'<={EXACT_TOL}',
        verdict(md <= EXACT_TOL))
    bm = {}
    for an in ('a', "a'", 'none'):
        m = {}
        for kk, p in ex[('nosig', an)][0].items():
            m[kk[1]] = m.get(kk[1], 0) + p
        bm[an] = m
    dP = max(abs(bm[x].get('B1', 0) - bm['none'].get('B1', 0)) for x in ('a', "a'"))
    ab['literal_nosig'] = bm
    row('ABL', 'literal resolver: Bob MZ stats vs Alice measures/not', f'P_B1: a={bm["a"].get("B1", 0):.4f}, '
        f'none={bm["none"].get("B1", 0):.4f}', 'equal', f'signals if dP>={ABLATION_FAIL}', abl_verdict(dP >= ABLATION_FAIL),
        f'dP={dP:.3f}')
    S = S_of([corr(ex[('chsh', s)][0]) for s in SETS])
    ab['literal_chsh'] = S
    row('ABL', 'literal resolver: CHSH A-first', f'S={S:.4f}', '2.8284', 'fail if S<=2', abl_verdict(S <= 2))
    # A4 loose merge
    jobs = [(('mz', phi), spec('mz_world', phi, chis=(PI / 2,), opts=dict(merge='loose'))) for phi in PH9]
    jobs += [(('chsh', s), spec('bell_world', CHSH[s[0]], ('pol', CHSH[s[1]]), 2, 6, opts=dict(merge='loose'))) for s in SETS]
    ex = exact_many(jobs, P)
    Ve = vis(ex[('mz', 0.0)][0].get(('DE',), 0), ex[('mz', PI)][0].get(('DE',), 0))
    ab['loose_marker_V'] = Ve
    ab['loose_marker_curve'] = [(phi, ex[('mz', phi)][0].get(('DE',), 0)) for phi in PH9]
    row('ABL', 'loose merge: full which-path marker', f'V={Ve:.4f}', '0', f'fail if dev>={ABLATION_FAIL}',
        abl_verdict(abs(Ve) >= ABLATION_FAIL))
    S = S_of([corr(ex[('chsh', s)][0]) for s in SETS])
    md = max(maxdiff(ex[('chsh', s)][0], ref.bell(CHSH[s[0]], CHSH[s[1]])) for s in SETS)
    ab['loose_chsh'] = S
    row('ABL', 'loose merge: CHSH A-first', f'S={S:.4f}, maxdiff={md:.3f}', '2.8284', f'fail if S<=2 or dev>={ABLATION_FAIL}',
        abl_verdict(S <= 2 or md >= ABLATION_FAIL))
    # A5 stale board (same-tick resolver ignores entries already posted)
    jobs = [('bs', spec('bs_world', 0.5, opts=dict(resolver='stale')))]
    jobs += [((tn, s), spec('bell_world', CHSH[s[0]], ('pol', CHSH[s[1]]), kA, kB, opts=dict(resolver='stale')))
             for tn, (kA, kB) in (('A-first', (2, 6)), ('equal', (4, 4))) for s in SETS]
    ex = exact_many(jobs, P)
    d = ex['bs'][0]
    ab['stale_bs'] = strkeys(d)
    md = maxdiff(d, ref.beam_splitter(0.5))
    row('ABL', 'same-tick resolver ignores board: 50/50 splitter', f'P(inconsistent)={d.get(("INCONSISTENT",), 0):.3f}',
        '0', f'fail if dev>={ABLATION_FAIL}', abl_verdict(md >= ABLATION_FAIL))
    for tn in ('A-first', 'equal'):
        S = S_of([corr(ex[(tn, s)][0]) for s in SETS])
        md = max(maxdiff(ex[(tn, s)][0], ref.bell(CHSH[s[0]], CHSH[s[1]])) for s in SETS)
        ab[f'stale_chsh_{tn}'] = S
        # NB: I first expected A-first to be a passing control; it is not, because Alice's own
        # two detectors (+/-) resolve on the same tick.  Reported as an ablation row.
        incons = sum(ex[(tn, s)][0].get(('INCONSISTENT',), 0) for s in SETS) / 4
        row('ABL', f'same-tick resolver ignores board: CHSH {tn}', f'S={S:.4f}, P(inconsistent)={incons:.3f}',
            '2.8284', f'fail if dev>={ABLATION_FAIL}', abl_verdict(md >= ABLATION_FAIL),
            'A-first still has same-tick +/- detectors' if tn == 'A-first' else 'Alice and Bob on the same tick')
    # A6 marker resolves (original plan's marker rule)
    jobs = [((c, phi), spec('mz_world', phi, chis=(c,), opts=dict(marker_resolves=True))) for c in chis for phi in (0.0, PI)]
    jobs += [(('er', phi), spec('mz_world', phi, chis=(PI / 2,), readout=PI / 4, release_tick=20,
                                opts=dict(marker_resolves=True))) for phi in (0.0, PI)]
    ex = exact_many(jobs, P)
    worst = max(abs(vis(ex[(c, 0.0)][0].get(('DE',), 0), ex[(c, PI)][0].get(('DE',), 0)) - math.cos(c)) for c in chis)
    ab['markres_V'] = [(c, vis(ex[(c, 0.0)][0].get(('DE',), 0), ex[(c, PI)][0].get(('DE',), 0))) for c in chis]
    row('ABL', 'marker resolves (POVM): partial-marker visibility', f'max|V-cos chi|={worst:.1e}', '0',
        f'fail if dev>={ABLATION_FAIL}', abl_verdict(worst >= ABLATION_FAIL), 'visibility alone cannot detect it')
    Vp = vis(pcond(ex[('er', 0.0)][0], 'DE', 1, 'm+'), pcond(ex[('er', PI)][0], 'DE', 1, 'm+'))
    ab['markres_eraser_V'] = Vp
    row('ABL', 'marker resolves: delayed eraser, V given m+', f'V={Vp:.4f}', '1', f'fail if dev>={ABLATION_FAIL}',
        abl_verdict(abs(Vp - 1) >= ABLATION_FAIL))
    DATA['ablations'] = ab

    P.close()
    P.join()
    out = dict(rows=ROWS, data=DATA, runtime_s=time.time() - T0)
    import pickle
    with open('results/tests.pkl', 'wb') as f:
        pickle.dump(out, f)
    with open('results/tests.json', 'w') as f:
        json.dump(clean(out), f, indent=1)
    n_pass = sum(1 for r in ROWS if r['result'] in ('PASS', 'FAILS (as predicted)', 'FAIL (expected)'))
    print(f'\n{n_pass}/{len(ROWS)} rows as required.  runtime {time.time() - T0:.0f}s')


if __name__ == '__main__':
    main()
