"""Compares the box runs (results/sources.json) with the pre-registered expectations.  -> results/sources.txt, verdicts.json"""
import json
import math
import os
from collections import defaultdict

import numpy as np

import c1_box
import c1_thresholds as TH

HERE = os.path.dirname(os.path.abspath(__file__))


def mean_sem(x):
    x = np.asarray(x, float)
    return float(x.mean()), (float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float('nan'))


def theory_sd(r):
    """Expected relative scatter of one run's energy from its mode count: sqrt(2 Sum P^2) / Sum P over all modes,
    P = exp(-k^2 R0^2) x averaging kernel (each mode's energy is exponentially distributed)."""
    box = c1_box.Box(r['n'], r['dt'], r['r0'])
    p = box.blur ** 2
    if r.get('n_avg', 1) > 1:
        x = 0.5 * box.omega_lf() * box.dt
        with np.errstate(invalid='ignore', divide='ignore'):
            p = p * np.where(x > 0, (np.sin(r['n_avg'] * x) / (r['n_avg'] * np.sin(np.where(x > 0, x, 1.0)))) ** 2, 1.0)
    return math.sqrt(2 * float((box.w * p * p).sum())) / float((box.w * p).sum())


def main():
    d = json.load(open(os.path.join(HERE, 'results', 'sources.json')))
    g = defaultdict(list)
    for r in d['runs']:
        g[r['name']].append(r)
    lines, V = [], {}

    def say(s=''):
        lines.append(s)
        print(s)

    def verdict(key, ok, text):
        V[key] = dict(passed=bool(ok), text=text)
        return 'PASS' if ok else 'FAIL'

    say(f"box runs: {len(d['runs'])} runs, wall {d['wall_s']:.0f} s, summed run time {d['cpu_s']:.0f} s; rates are "
        f"energy left in free waves after switch-off / driving time, in box units (G = c = 1, S = 1 unless stated)")
    say('rate = 2 pi S n_k is the reviewer\'s estimate; n_k is the box mode sum (continuum value differs by < 1%)')
    say()
    # ---- (i)
    rs = g['main_t00']
    ratio = [r['e_00_free_rate'] / (2 * math.pi * r['s_density'] * r['nk']) for r in rs]
    ratio_slope = [r['e_00_slope'] / (2 * math.pi * r['s_density'] * r['nk']) for r in rs]
    m, s = mean_sem(ratio)
    ms, ss = mean_sem(ratio_slope)
    lo, hi = TH.T00_RATE_RATIO[0] - TH.T00_RATE_RATIO[1], TH.T00_RATE_RATIO[0] + TH.T00_RATE_RATIO[1]
    say('== (i) T00-only record (the rule as written) ==')
    say(f"   du/dt / (2 pi S n_k) = {m:.4f} +- {s:.4f} ({len(rs)} seeds: {', '.join(f'{x:.4f}' for x in ratio)});  "
        f"slope estimator {ms:.3f} +- {ss:.3f};  expected {TH.T00_RATE_RATIO[0]:.2f} +- {TH.T00_RATE_RATIO[1]:.2f}: "
        f"{verdict('t00_rate', lo <= m <= hi, f'{m:.4f} +- {s:.4f}')}")
    tsd = theory_sd(rs[0])
    say(f"   scatter expected from the mode count: {tsd:.3f} per run, {tsd / math.sqrt(len(rs)):.3f} for the mean (the +- above "
        f"is the seed scatter of only {len(rs)} runs and is too small); deviation from 1: {(m - 1) / (tsd / math.sqrt(len(rs))):+.1f} sigma")
    V['t00_rate']['theory_sem'] = tsd / math.sqrt(len(rs))
    say(f"   box n_k / continuum 1/(8 pi^1.5 R0^3) = {rs[0]['nk'] / rs[0]['nk_continuum']:.4f}")
    tt = max(r['e_tt_free_rate'] / r['e_00_free_rate'] for r in rs)
    say(f"   tensor (TT) share of the energy: {tt:.1e} (limit {TH.T00_TENSOR_SHARE_MAX:g}): "
        f"{verdict('t00_tt', tt <= TH.T00_TENSOR_SHARE_MAX, f'{tt:.1e}')}   [zero by construction: only hb00 is driven]")
    ex = [r['c_exponent'] for r in rs]
    me, se = mean_sem(ex)
    cv = [r['c_over_v_last_driven'] for r in rs]
    ok = abs(me - TH.T00_CONSTRAINT_EXPONENT[0]) <= TH.T00_CONSTRAINT_EXPONENT[1]
    say(f"   constraint residual: rms |d_mu hb^(mu nu)| / rms |d_t hb| = {np.mean(cv):.2f} at the end; grows as t^{me:.3f} "
        f"(+- {se:.3f}; expected 0.5 +- 0.1): {verdict('t00_constraint', ok, f't^{me:.3f}')}")
    say(f"   positive-sum and GR-like energies are identical here (ratio {rs[0]['e_gr_free_rate'] / rs[0]['e_pos_free_rate']:.6f})")
    rate_i = float(np.mean([r['e_00_free_rate'] / r['s_density'] for r in rs]))
    # ---- (ii)
    rs = g['main_white_m']
    say('== (ii) conserved record, white M_ij ==')
    r_tt00 = [r['e_tt_free_rate'] / r['e_00_free_rate'] for r in rs]
    m, s = mean_sem(r_tt00)
    ok = TH.WHITE_M_TT_OVER_SCALAR[0] <= m <= TH.WHITE_M_TT_OVER_SCALAR[1]
    say(f"   tensor rate / hb00 rate (same run) = {m:.3f} +- {s:.3f}  (my analytic value {TH.WHITE_M_TT_OVER_SCALAR_ANALYTIC:g}; "
        f"plan: within 10x): {verdict('white_tt', ok, f'{m:.3f}')}")
    # absolute: TT rate = 8 pi S_M <k^4> (analytic), i.e. 4 x (2 pi S_M nk4)
    r_abs = [r['e_tt_free_rate'] / (8 * math.pi * r['s_density'] * r['nk4']) for r in rs]
    ma, sa = mean_sem(r_abs)
    say(f"   tensor rate / (8 pi S_M <k^4>_box) = {ma:.3f} +- {sa:.3f}   (<k^4>_box = mode sum of k^4 exp(-k^2 R0^2); "
        f"continuum 15/(4 R0^4) x n_k)")
    V['white_tt_abs'] = dict(value=ma, sem=sa)
    rg = [r['e_gr_free_rate'] / r['e_tt_free_rate'] for r in rs]
    rp = [r['e_pos_free_rate'] / r['e_tt_free_rate'] for r in rs]
    say(f"   GR-like energy / tensor energy = {np.mean(rg):.4f};  positive-sum energy / tensor energy = {np.mean(rp):.3f}")
    V['white_gr_over_tt'] = float(np.mean(rg))
    V['white_pos_over_tt'] = float(np.mean(rp))
    cv = max(r['c_over_v_last_driven'] for r in rs)
    say(f"   constraint residual / rms |d_t hb| = {cv:.1e} (limit {TH.CONSERVED_CONSTRAINT_MAX:g}): "
        f"{verdict('white_constraint', cv <= TH.CONSERVED_CONSTRAINT_MAX, f'{cv:.1e}')}")
    sl = [r['e_tt_slope'] / r['e_tt_free_rate'] for r in rs]
    say(f"   slope estimator / free-wave estimator (tensor): {np.mean(sl):.3f}")
    # ---- (iii)
    rs = g['main_breathing']
    say('== (iii) conserved breathing record, M_ij = delta_ij m ==')
    cv = max(r['c_over_v_last_driven'] for r in rs)
    say(f"   constraint residual / rms |d_t hb| = {cv:.1e} (limit {TH.CONSERVED_CONSTRAINT_MAX:g}): "
        f"{verdict('breathing_constraint', cv <= TH.CONSERVED_CONSTRAINT_MAX, f'{cv:.1e}')}")
    t1 = max(abs(r['e_tt_free_rate']) / r['e_00_free_rate'] for r in rs)
    t2 = max(abs(r['e_tt_free_rate']) for r in rs) / rate_i
    ok = t1 <= TH.BREATHING_TENSOR_MAX and t2 <= TH.BREATHING_TENSOR_MAX
    say(f"   tensor energy rate: {t1:.1e} of its own hb00 rate, {t2:.1e} of the source-(i) rate at equal S "
        f"(limit {TH.BREATHING_TENSOR_MAX:g}): {verdict('breathing_tt', ok, f'{max(t1, t2):.1e}')}")
    p00 = [r['e_pos_free_rate'] / r['e_00_free_rate'] for r in rs]
    m, s = mean_sem(p00)
    ok = abs(m - TH.BREATHING_POSITIVE_OVER_00[0]) <= TH.BREATHING_POSITIVE_OVER_00[1]
    say(f"   positive-sum rate / hb00 rate = {m:.3f} +- {s:.3f} (analytic 11 +- 0.5): {verdict('breathing_pos', ok, f'{m:.3f}')}")
    pabs = [r['e_pos_free_rate'] / (22 * math.pi * r['s_density'] * r['nk4']) for r in rs]
    say(f"   positive-sum rate / (22 pi S_m <k^4>_box) = {np.mean(pabs):.3f}   -> in the continuum 11 x 15/4 = 41 x the "
        f"source-(i) rate when S_m = S R0^4")
    V['breathing_pos_abs'] = float(np.mean(pabs))
    gr = [r['e_gr_free_rate'] / r['e_pos_free_rate'] for r in rs]
    m, s = mean_sem(gr)
    say(f"   GR-like rate / positive-sum rate = {m:+.2e} +- {s:.1e} (limit {TH.BREATHING_GR_ENERGY_MAX}): "
        f"{verdict('breathing_gr', abs(m) <= TH.BREATHING_GR_ENERGY_MAX, f'{m:+.2e}')}")
    a = np.mean([r['e_gr_free_rate'] / r['e_pos_free_rate'] for r in g['breathing_dt=0.25']])
    b = np.mean([r['e_gr_free_rate'] / r['e_pos_free_rate'] for r in g['breathing_dt=0.125']])
    ok = abs(a / b - 4) <= 1.5 if b != 0 else False
    say(f"   time-step dependence (N = 32): GR-like / positive at dt = 0.25: {a:+.3e}, at dt = 0.125: {b:+.3e}, ratio "
        f"{a / b:.2f} (expected 4 +- 1.5 for a dt^2 error): {verdict('breathing_gr_dt', ok, f'{a / b:.2f}')}")
    # ---- (iv)
    say('== (iv) time-averaged record (boxcar over tau) ==')
    tav = {}
    for tau in TH.TAUS:
        rs = g[f'tavg_{tau:g}']
        ratio = [r['e_00_free_rate'] / (2 * math.pi * r['s_density'] * r['nk']) for r in rs]
        m, s = mean_sem(ratio)
        fall = rs[0]['nk'] / g['main_t00'][0]['nk']
        meas_fall = np.mean([r['e_00_free_rate'] for r in rs]) / rate_i
        ok = abs(m - TH.TAVG_RATE_VS_NK[0]) <= TH.TAVG_RATE_VS_NK[1]
        asym = 4 * rs[0]['r0'] ** 2 / tau ** 2
        tsd = theory_sd(rs[0]) / math.sqrt(len(rs))
        tav[tau] = dict(ratio=m, sem=s, nk_ratio=fall, measured_fall=float(meas_fall), passed=bool(ok), theory_sem=tsd)
        say(f"   tau = {tau:g}: rate / (2 pi S n_k(tau)) = {m:.3f} +- {s:.3f} (seed scatter; mode count gives +- {tsd:.3f}; expected 1.00 +- {TH.TAVG_RATE_VS_NK[1]}): "
            f"{'PASS' if ok else 'FAIL'};  rate / un-averaged rate = {meas_fall:.4f} (n_k ratio {fall:.4f}; "
            f"large-tau form 4 R0^2/(c tau)^2 = {asym:.4f})")
    V['tavg'] = dict(passed=all(v['passed'] for v in tav.values()), rows={str(k): v for k, v in tav.items()})
    # ---- scalings
    say('== scalings of source (i): rate / (2 pi S n_k) ==')
    allok = True
    sc = {}
    for name in ('scale_R0=1', 'scale_R0=2', 'scale_N=32', 'scale_N=48', 'scale_S=4', 'poisson_empty', 'poisson_b=4x'):
        rs = g[name]
        ratio = [r['e_00_free_rate'] / (2 * math.pi * r['s_density'] * r['nk']) for r in rs]
        m, s = mean_sem(ratio)
        ok = abs(m - 1) <= TH.SCALING_TOL
        allok &= ok
        s = theory_sd(rs[0]) / math.sqrt(len(rs))            # mode-count scatter, not the few-seed scatter
        sc[name] = dict(ratio=m, sem=s, nk=rs[0]['nk'], n=rs[0]['n'], r0=rs[0]['r0'], S=rs[0]['s_density'],
                        rate=float(np.mean([r['e_00_free_rate'] for r in rs])))
        say(f"   {name:<15} N = {rs[0]['n']}, R0 = {rs[0]['r0']}, S = {rs[0]['s_density']:g}: {m:.4f} +- {s:.4f} "
            f"({len(rs)} seeds; absolute rate {sc[name]['rate']:.4e}): {'PASS' if ok else 'FAIL'}")
    say('   (+- here is the scatter expected from the mode count)')
    sc['main'] = dict(sem=V['t00_rate']['theory_sem'], ratio=float(np.mean([r['e_00_free_rate'] / (2 * math.pi * r['nk']) for r in g['main_t00']])),
                      nk=g['main_t00'][0]['nk'], n=TH.N_MAIN, r0=TH.R0_MAIN, S=1.0, rate=rate_i)
    V['scalings'] = dict(passed=bool(allok), rows=sc, tol=TH.SCALING_TOL)
    say(f"   all within {TH.SCALING_TOL:.0%}: {'PASS' if allok else 'FAIL'}   (rate follows S, R0^-3 through n_k, and is "
        f"independent of box size)")
    e = np.mean([r['e_00_free_rate'] for r in g['poisson_empty']])
    mm = np.mean([r['e_00_free_rate'] for r in g['poisson_matter']])
    se = theory_sd(g['poisson_empty'][0]) * math.sqrt(1 / len(g['poisson_empty']) + 1 / len(g['poisson_matter'])) * mm / e
    ok = abs(mm / e - 1.01) <= TH.MATTER_INDEPENDENCE_TOL
    say(f"   click record with uniform matter (s1 n = 0.01 b) / empty: {mm / e:.4f} +- {se:.4f} (expected 1.01 +- "
        f"{TH.MATTER_INDEPENDENCE_TOL}): {verdict('matter_independent', ok, f'{mm / e:.4f} +- {se:.4f}')}")
    json.dump(V, open(os.path.join(HERE, 'results', 'verdicts.json'), 'w'), indent=1)
    open(os.path.join(HERE, 'results', 'sources.txt'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
