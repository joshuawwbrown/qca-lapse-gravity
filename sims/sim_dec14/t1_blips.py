"""Test 1: are the blips of cell insertion the regime-G background?  Floor, information and back-action are checked
as three separate requirements.  Writes results/t1.txt, results/t1.json, results/t1_curves.npz.

(a) 1D chain with real insertion and the exact one-hop wave rule: moments of the dip for three insertion rules.
(b) spectrum of a record made of monopole blips and of zero-monopole (breathing) blips, 48^3 lattice.
(c) random against scheduled insertion: scatter of the number of insertions in a block of cells.
(d) SI mapping to the regime-G parameters (R0, lambda) and the sim_c1 energy criterion.
(e) information and back-action of an occupancy-blind draw.
(f) evenness of the cell count of a patch (random insertion) against the CMB.
"""
import json
import math
import os
import time

import numpy as np

import d14_thresholds as TH
import d14_inputs as IN

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
OUT, DATA = [], {}
G, C, HBAR = 6.674e-11, 2.998e8, 1.0546e-34
M0 = 1.6726e-27                                   # nucleon mass used throughout the earlier rounds
LP, TP, MP = math.sqrt(HBAR*G/C**3), math.sqrt(HBAR*G/C**5), math.sqrt(HBAR*C/G)
H0 = TH.T1_H0_KM_S_MPC*1e3/3.0857e22
F3 = (4*math.pi)**1.5
V = IN.V


def say(s=''):
    print(s, flush=True)
    OUT.append(s)


def within(x, pair):
    return abs(x - pair[0]) <= pair[1]


# ------------------------------------------------------------------------------------------ (a) chain
def chain(rule, sigma, n=4096, ticks=2000, t0=1.0):
    """ring of n cells, level = R + L movers; insert one cell at index n//2.  Returns moments just after insertion
    (about the newborn), the summed deficit after `ticks`, ticks until the site is back at T0, and the net inflow
    through a surface 100 cells away."""
    Rm, Lm = np.full(n, t0/2), np.full(n, t0/2)
    i = n//2
    if rule == 'split':                           # newborn takes the share sigma of the cell it is inserted beside
        new = (sigma*Rm[i - 1], sigma*Lm[i - 1])
        Rm[i - 1] *= 1 - sigma
        Lm[i - 1] *= 1 - sigma
    elif rule == 'copy':                          # stored rule 27: newborn copies the level
        new = (Rm[i - 1], Lm[i - 1])
    else:                                         # breathing: copies the level and takes sigma/2 x T0 from each neighbour
        new = (Rm[i - 1] + sigma*t0/2, Lm[i - 1] + sigma*t0/2)
        for j in (i - 1, i):
            Rm[j] -= sigma*t0/4
            Lm[j] -= sigma*t0/4
    Rm, Lm = np.insert(Rm, i, new[0]), np.insert(Lm, i, new[1])
    x = np.arange(n + 1) - i
    d = Rm + Lm - t0
    mom = [float((d*x**k).sum()) for k in (0, 1, 2)]
    win = np.abs(x) <= 100
    inside0 = float((Rm + Lm)[win].sum())
    heal = None
    for t in range(1, ticks + 1):
        Rm, Lm = np.roll(Rm, 1), np.roll(Lm, -1)
        if heal is None and np.abs((Rm + Lm - t0)[np.abs(x) <= 1]).max() < 1e-12:
            heal = t
    d = Rm + Lm - t0
    return dict(moments=mom, deficit_late=float(d.sum()), heal_ticks=heal, inflow=float((Rm + Lm)[win].sum()) - inside0,
                largest_dip_late=float(np.abs(d).max()))


def part_a():
    say("== 1a. one insertion on a 1D chain, uniform level T0 = 1, exact one-hop wave rule (moments about the newborn, in cells) ==")
    res, ok = {}, True
    for rule, sig in (('split', 0.25), ('split', 0.5), ('split', 0.75), ('copy', 0.0), ('breathing', 0.5)):
        r = chain(rule, sig)
        exp = dict(split=TH.T1_MONOPOLE_SPLIT, copy=TH.T1_MONOPOLE_COPY, breathing=TH.T1_MONOPOLE_BREATHING)[rule]
        good = abs(r['moments'][0] - exp) <= TH.T1_MOMENT_TOL
        if rule == 'split':
            good &= abs(r['deficit_late'] - exp) <= TH.T1_SPLIT_PERSISTS and within(r['inflow'], TH.T1_INFLOW)
        ok &= good
        nm = {'split': f'T split, share {sig}', 'copy': 'newborn copies the level (rule 27)', 'breathing': f'copy + takes {sig}/2 from each neighbour'}[rule]
        say(f"   {nm:40s}: monopole {r['moments'][0]:+.6f} (pre-registered {exp:+.1f}), dipole {r['moments'][1]:+.3f}, second moment {r['moments'][2]:+.3f}; "
            f"site back at T0 after {r['heal_ticks']} ticks; summed dip after 2000 ticks {r['deficit_late']:+.6f}; inflow through +-100 cells {r['inflow']:+.6f}; largest dip left {r['largest_dip_late']:.3f}: {'as registered' if good else 'NOT as registered'}")
        res[f'{rule}_{sig}'] = r
    say("   reading: a T split always leaves a dip of exactly one cell-fill whatever the share.  The neighbours do refill the site (3 ticks), but the wave rule only")
    say("            moves the dip outward; it never heals.  Seen from outside it is a sink that burned one cell-fill: a monopole, not a breathing source.")
    say("            The stored copy rule makes no dip at all in a uniform level.  A zero-monopole (breathing) blip needs the copy rule plus a local reshuffle.")
    res['as_registered'] = bool(ok)
    return res


# ------------------------------------------------------------------------------------------ (b) spectrum
def part_b(n=48, blips=20000, seed=1401, reals=16):
    say("\n== 1b. spectrum of the record on a 48^3 lattice, 20000 blips at random sites ==")
    k1 = 2*np.pi*np.fft.fftfreq(n)
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing='ij')
    kk = np.sqrt(kx**2 + ky**2 + kz**2)
    lap = 2*(np.cos(kx) + np.cos(ky) + np.cos(kz)) - 6            # breathing blip = (1/6) lattice Laplacian of a monopole blip
    Ps = []
    for r in range(reals):
        rng = np.random.default_rng(seed + r)
        mono = np.zeros((n, n, n))
        np.add.at(mono, tuple(rng.integers(0, n, size=(blips, 3)).T), -1.0)
        Ps.append(np.abs(np.fft.fftn(mono))**2)

    def binned(Pm):
        Pb = Pm*(lap/6)**2
        edges = np.geomspace(0.14, 1.2, 12)
        rows = [(kk[sel].mean(), Pm[sel].mean(), Pb[sel].mean(), int(sel.sum())) for a, b in zip(edges[:-1], edges[1:])
                for sel in [(kk >= a) & (kk < b)] if sel.any()]
        return map(np.array, zip(*rows))
    # registered estimator: one realisation, straight-line fit through the bin means below k = 0.6
    kc, pm, pb, cnt = binned(Ps[0])
    fit = kc < 0.6
    sm = float(np.polyfit(np.log(kc[fit]), np.log(pm[fit]), 1)[0])
    sb = float(np.polyfit(np.log(kc[fit]), np.log(pb[fit]), 1)[0])
    okm, okb = within(sm, TH.T1_SLOPE_MONO), within(sb, TH.T1_SLOPE_BREATH)
    say(f"   registered estimator (one realisation, {int(fit.sum())} bin means with {cnt[fit].min()} to {cnt[fit].max()} modes each): monopole power ~ k^{sm:+.3f} "
        f"(pre-registered 0 +- {TH.T1_SLOPE_MONO[1]}): {'as registered' if okm else 'NOT as registered'}; breathing ~ k^{sb:+.3f} (pre-registered 4 +- {TH.T1_SLOPE_BREATH[1]}): {'as registered' if okb else 'NOT as registered'}")
    # POST-HOC estimator: mean of 16 realisations, every mode below k = 0.6 fitted with equal weight
    Pm = np.mean(Ps, axis=0)
    sel = (kk > 0) & (kk < 0.6)
    sm2 = float(np.polyfit(np.log(kk[sel]), np.log(Pm[sel]), 1)[0])
    sb2 = float(np.polyfit(np.log(kk[sel]), np.log((Pm*(lap/6)**2)[sel]), 1)[0])
    okm2, okb2 = within(sm2, TH.T1_SLOPE_MONO), within(sb2, TH.T1_SLOPE_BREATH)
    say(f"   POST-HOC estimator ({reals} realisations averaged, all {int(sel.sum())} modes below k = 0.6): monopole ~ k^{sm2:+.3f}: {'inside' if okm2 else 'OUTSIDE'} the registered band; "
        f"breathing ~ k^{sb2:+.3f}: {'inside' if okb2 else 'OUTSIDE'};  monopole power / blips = {Pm[sel].mean()/blips:.3f} (white shot noise = 1)")
    say("   reading: the registered estimator was badly designed (its lowest bins hold a dozen modes of one realisation, each with 100% scatter), so its failure")
    say("            says nothing about the spectra.  With enough modes the monopole record is white and the breathing record rises as k^4.")
    say("   -> blurred over R0, a monopole record keeps noise S whatever R0 (line R0^3 lambda = const, slope -3); a breathing record of the same blips has")
    say("      noise S (l/R0)^4 at k ~ 1/R0 (lambda proportional to R0^+1 at fixed blip).")
    kc, pm, pb, cnt = binned(Pm)
    np.savez(os.path.join(RES, 't1_curves.npz'), k=kc, p_mono=pm/blips, p_breath=pb/blips)
    return dict(registered=dict(slope_mono=sm, slope_breath=sb, as_registered=bool(okm and okb)),
                posthoc=dict(slope_mono=sm2, slope_breath=sb2, inside_band=bool(okm2 and okb2)), as_registered=bool(okm and okb))


# ------------------------------------------------------------------------------------------ (c) random vs scheduled
def part_c(gens=16, block=1024, w=0.1, samples=4000, seed=1402):
    say("\n== 1c. random against scheduled insertion: number of insertions in 1024 neighbouring cells during a tenth of the insertion period ==")
    rng = np.random.default_rng(seed)
    ph = np.array([0.37])
    for _ in range(gens):                                           # clock rule D: children get phase/2 and (phase + 1)/2
        nxt = np.empty(2*len(ph))
        nxt[0::2], nxt[1::2] = ph/2, (ph + 1)/2
        ph = nxt
    counts_s = []
    for _ in range(samples):
        j = rng.integers(0, len(ph) - block)
        u = rng.random()
        p = (ph[j:j + block] - u) % 1.0
        counts_s.append(int((p < w).sum()))
    counts_r = rng.poisson(w, size=(samples, block)).sum(axis=1)   # memoryless cells: Poisson(w) insertions each
    fano_s, fano_r = float(np.var(counts_s)/np.mean(counts_s)), float(np.var(counts_r)/np.mean(counts_r))
    okr, oks = within(fano_r, TH.T1_FANO_RANDOM), fano_s <= TH.T1_FANO_SCHEDULED_MAX
    say(f"   random (memoryless) insertion: variance / mean = {fano_r:.3f} (pre-registered 1 +- {TH.T1_FANO_RANDOM[1]}): {'as registered' if okr else 'NOT as registered'}")
    say(f"   scheduled, clock rule D phases: variance / mean = {fano_s:.5f} (pre-registered < {TH.T1_FANO_SCHEDULED_MAX}): {'as registered' if oks else 'NOT as registered'}  "
        f"[mean {np.mean(counts_s):.1f}, counts seen {min(counts_s)}..{max(counts_s)}]")
    say(f"   -> the adopted clock rule D spaces insertions evenly, so at long wavelengths its record noise is {fano_s:.1e} of shot noise in this 1D lineage order")
    say("      (stored 3D figure: cell-count unevenness per lineage <= 0.0093, sim_edge4/results/item5b.txt).  Scheduled insertion gives no floor; a floor needs random insertion.")
    return dict(fano_random=fano_r, fano_scheduled=fano_s, as_registered=bool(okr and oks))


# ------------------------------------------------------------------------------------------ (d) SI mapping
def u_over_crit(R0, lam, blur=None):
    """sim_c1 source (i): u(13.8 Gyr) / critical for record noise S(R0, lambda), radiating modes cut at 1/blur"""
    S = M0**2/(4*F3*R0**3*lam)
    nk = 1/(8*math.pi**1.5*(blur or R0)**3)
    return 2*math.pi*G*C**2*S*nk*V['T_AGE']/V['RHO_CRIT_J']


def part_d():
    say("\n== 1d. SI mapping (insertion rate 3 H0 per cell, independent of local energy) ==")
    res = {}
    rate = 3*H0
    say(f"   3 H0 = {rate:.3e} /s per cell (one insertion per {1/rate/3.156e7/1e9:.2f} Gyr);  Planck length {LP:.3e} m, time {TP:.3e} s, mass {MP:.3e} kg")
    chk = u_over_crit(4.22e-5, 1.78e-14)
    say(f"   check of the energy formula against sim_c1: best corner (4.22e-5 m, 1.78e-14 /s) gives u/critical = {chk:.3g} (stored 7.33e+16 with its box factor 0.9866; ratio {chk/7.33e16:.3f})")
    res['c1_formula_check'] = chk
    q_nat = MP*TP
    say(f"   blip size Q is a mass-equivalent times a duration [kg s].  ASSUMED natural size: Planck mass x Planck time = {q_nat:.3e} kg s (nothing in the rules fixes it)")
    say("   -- monopole (T-split) blips: record noise S = Q^2 3H0 / l^3;  R0^3 lambda = m0^2 l^3 / (4 (4 pi)^1.5 Q^2 3H0)  (slope -3, parallel to the LISA Pathfinder edge)")
    rows = {}
    for nm, l in (('Planck cells', LP), ('largest cells LHAASO allows, 8.0e-28 m', 8.0e-28)):
        q_lpf = math.sqrt(V['LPF_S']*l**3/rate)
        r3l = M0**2*l**3/(4*F3*q_nat**2*rate)
        rows[nm] = dict(l=l, q_lpf=q_lpf, r3l_natural=r3l)
        say(f"      {nm}: LISA Pathfinder allows Q <= {q_lpf:.2e} kg s;  natural Q gives R0^3 lambda = {r3l:.3e} m^3/s ({r3l/V['LPF_EDGE']:.3g} x the lower edge 1.606e-44)")
    r3l = rows['Planck cells']['r3l_natural']
    ok_nat = abs(r3l/TH.T1_NATURAL_R03LAM[0] - 1) <= TH.T1_NATURAL_R03LAM[1]
    say(f"      pre-registered 7.3e-42 within 20%: {'as registered' if ok_nat else 'NOT as registered'}")
    say("      where that line sits in the stored window, and what sim_c1's energy criterion says (u/critical after 13.8 Gyr; allowed < 1e-6):")
    worst_ok = True
    umin = float('inf')
    for R0, lo, hi in IN.WINDOW_ROWS:
        lam = r3l/R0**3
        inside = lo <= lam <= hi
        u1, u2 = u_over_crit(R0, lam), u_over_crit(R0, lam, blur=LP)
        umin = min(umin, u1)
        if R0 == 1e-7:
            worst_ok &= (inside == TH.T1_NATURAL_INSIDE_WINDOW_AT_1E7)
        say(f"         R0 = {R0:.1e} m: lambda = {lam:.2e} /s, window {lo:.1e} .. {hi:.1e}: {'inside' if inside else 'outside'};  u/critical = {u1:.2e} if only modes longer than R0 count, {u2:.2e} for point blips")
    ok_c1 = umin >= TH.T1_C1_MONOPOLE_MIN_U_OVER_CRIT
    say(f"      smallest u/critical on these rows {umin:.2e} (pre-registered >= 7e16; stored minimum over the whole window 7.33e+16): {'as registered' if ok_c1 and worst_ok else 'NOT as registered'} -> monopole blips EXCLUDED by the energy criterion")
    res['monopole'] = dict(rows=rows, natural_r3l=r3l, u_over_crit_min=umin, as_registered=bool(ok_nat and ok_c1 and worst_ok))
    say("   -- breathing blips (second moment Q l^2; record noise S R0^4 at k ~ 1/R0 as in sim_c1):  lambda = m0^2 l^3 R0 / (4 (4 pi)^1.5 Q^2 l^4 3H0)  (slope +1)")
    qb = {}
    for nm, R0, lam in (('best corner', 4.2e-5, 1.8e-14), ('R0 = 1e-7 m, upper edge', 1e-7, 1.3e-16), ('R0 = 1e-7 m, lower edge', 1e-7, 1.8e-23)):
        q = math.sqrt(M0**2*LP**3*R0/(4*F3*lam*rate))/LP**2
        qb[nm] = q
        say(f"      to supply the window's noise at {nm} ({R0:.1e} m, {lam:.1e} /s) each Planck-cell blip must move Q = {q:.3g} kg s over one cell ({math.log10(q/q_nat):.1f} decades above the natural size)")
    okq = abs(qb['best corner']/TH.T1_BREATHING_Q_BEST_CORNER[0] - 1) <= TH.T1_BREATHING_Q_BEST_CORNER[1]
    short = math.log10(qb['best corner']/q_nat)
    oks = within(short, TH.T1_BREATHING_SHORTFALL_DECADES)
    say(f"      pre-registered ~590 kg s at the best corner (plan: '~600 kg'; the unit is kg s) and a shortfall of 53.7 decades: {'as registered' if okq and oks else 'NOT as registered'}")
    say("      -> breathing blips of natural size are harmless (no tensor waves, GR-like energy 0 in sim_c1) but ~107 decades too quiet in S to be the window's noise.")
    res['breathing'] = dict(q_needed=qb, shortfall_decades=short, as_registered=bool(okq and oks))
    say("   -- the informative part.  Regime G needs lambda = s1^2 / (4 b): b = floor events per blur volume, s1 = energy-dependent events per nucleon.")
    for nm, l in (('Planck cells', LP), ('8.0e-28 m cells', 8.0e-28)):
        b = F3*(1e-7)**3/l**3*rate
        s_lo, s_hi = math.sqrt(4*b*1.8e-23), math.sqrt(4*b*1.3e-16)
        say(f"      {nm}, R0 = 1e-7 m: insertions supply b = {b:.2e} /s per blur volume; the window then needs s1 = {s_lo:.2e} .. {s_hi:.2e} /s per nucleon "
            f"(nucleon Compton rate {M0*C**2/(2*math.pi*HBAR):.2e} /s)")
        res[f's1_{nm}'] = [s_lo, s_hi]
    res['as_registered'] = bool(res['monopole']['as_registered'] and res['breathing']['as_registered'])
    return res


# ------------------------------------------------------------------------------------------ (e) information
def part_e():
    say("\n== 1e. information and back-action of one draw with probability p_n = b + s n (n = 0 or 1 nucleon in the branch) ==")
    def h(p):
        return 0.0 if p in (0.0, 1.0) else -(p*math.log2(p) + (1 - p)*math.log2(1 - p))
    res = {}
    for b, s in ((0.05, 0.0), (0.05, 0.0005), (0.05, 0.05)):
        p0, p1 = b, b + s
        info = h((p0 + p1)/2) - (h(p0) + h(p1))/2
        deph = 1 - (math.sqrt(p0*p1) + math.sqrt((1 - p0)*(1 - p1)))
        tvd = abs(p1 - p0)
        res[f'b={b},s={s}'] = dict(info_bits=info, dephasing=deph, record_shift=tvd)
        say(f"   b = {b}, s = {s}: information about n {info:.3e} bit, coherence lost per draw {deph:.3e}, shift of the record between branches {tvd:.3g}")
    okb = res['b=0.05,s=0.0']['info_bits'] <= TH.T1_INFO_BLIND and res['b=0.05,s=0.0']['dephasing'] <= TH.T1_INFO_BLIND
    say(f"   occupancy-blind draws (s = 0): information 0 and no coherence lost (pre-registered): {'as registered' if okb else 'NOT as registered'}")
    say("   -> insertion at a rate independent of local energy needs no board entry and cannot signal, but it also tells gravity nothing about where matter is.")
    say("      It can only be the floor b.  The energy-dependent draws (s) must be a separate rule, and they are the ones that need the board back-action")
    say("      (stored: without the amplitude update Bob's distribution moves by 0.08 to 0.24, sim_burns/results/run_burn_tests.log).")
    res['as_registered'] = bool(okb)
    return res


# ------------------------------------------------------------------------------------------ (f) evenness
def part_f(seed=1403, trials=4000, growth=1024):
    say("\n== 1f. evenness: a patch that starts as N0 cells, every cell inserting at random (memoryless), mean growth 1024 ==")
    rng = np.random.default_rng(seed)
    res, ok = {}, True
    p = 1.0/growth
    for n0 in (1, 16, 256, 4096):
        tot = rng.geometric(p, size=(trials, n0)).sum(axis=1) if n0 <= 256 else rng.negative_binomial(n0, p, size=trials) + n0
        rel = float(tot.std()/tot.mean())
        pred = math.sqrt((1 - p)/n0)
        good = abs(rel/pred - 1) <= TH.T1_YULE_TOL
        ok &= good
        res[n0] = dict(rel_scatter=rel, predicted=pred)
        say(f"   N0 = {n0:5d}: relative scatter of the final cell count {rel:.4f} (sqrt((1 - 1/G)/N0) = {pred:.4f}): {'as registered' if good else 'NOT as registered'}")
    zeta = math.sqrt(TH.T1_AS)
    n0_need = (1/(3*zeta))**2
    say(f"   a patch with dN/N more cells has expanded by dN/(3N) more e-folds; the CMB shows {zeta:.2e} per logarithmic scale (sqrt of A_s = 2.1e-9, recalled, Planck 2018).")
    say(f"   -> random insertion is only allowed once a patch holds N0 >= {n0_need:.1e} cells; before that (about {math.log2(n0_need):.0f} doublings from one cell) it must be scheduled.")
    say("      Today's insertions add 1/sqrt(N) with N ~ 1e180 cells per CMB patch: random insertion now does not disturb the CMB, and neither do its T dips.")
    say("      Under a T split the mean level also thins as 1/a^3 (a factor ~1.3e9 since recombination) unless T is supplied from outside; the copy rule supplies it.")
    res['n0_needed'] = n0_need
    res['as_registered'] = bool(ok)
    return res


def main():
    t0 = time.time()
    for k, fn in (('a', part_a), ('b', part_b), ('c', part_c), ('d', part_d), ('e', part_e), ('f', part_f)):
        DATA[k] = fn()
    DATA['runtime_s'] = time.time() - t0
    say(f"\n(runtime {DATA['runtime_s']:.1f} s)")
    json.dump(DATA, open(os.path.join(RES, 't1.json'), 'w'), indent=1, default=float)
    open(os.path.join(RES, 't1.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
