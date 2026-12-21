"""Item 1: photon timing exclusion map (analysis).  Also serves the observational part of item 4 (Test 2).

Rule (author): a photon burns T on every hop in proportion to its energy.  Informative (recorded) burns:
    regime P:  rate = s1 * E / (m0 c^2)            [1/s]   s1 = informative burns per nucleon per second
    regime G:  rate = lambda * (E / m0 c^2)^2      [1/s]   floor-dominated; equals CSL(lambda, r_C = R0)
Each informative burn localises to the blur length R0 and so kicks the photon by q = hbar / R0 in a random
direction (order of magnitude; isotropic, each transverse component has variance q^2/3).

What is computed, per (R0, s1) and (R0, lambda):
  * number of kicks, image displacement and geometric delay of photons from a source at redshift z_s (Monte Carlo
    of broken straight lines between source and observer, comoving flat space, energies redshifting);
  * GRB 090510: probability that the 31 GeV photon arrives within its observed lag; on-time share at ~MeV;
  * a z = 7.08 quasar seen by Chandra as a point source: share of 2 keV photons kept within the resolution;
  * CMB: photons knocked out of the spectrum after recombination (FIRAS rms), energy diffusion (y) and energy
    injected before recombination (y, mu);
  * chromatic delay if waiting for T is linear in the photon's cost: the T budget per cell per tick.
The map is combined with the Plan D window (sim_burns/results/window.json).
Run: python3 photon_map.py   ->  results/item1.json, results/item1.txt, plots/item1_*.png
"""
import json, math, os, sys, time
import numpy as np
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, ROOT)
import thresholds as TH

T0 = time.time()
LINES = []


def say(s=''):
    LINES.append(s); print(s, flush=True)


HBARC = 1.9733e-7          # eV m
M0C2 = 931.494e6           # eV
KT0 = 8.617333e-5*2.725    # eV, CMB today (T = 2.725 K)
H0 = 67.4/3.0857e19        # 1/s
OM, OR = 0.30, 9.2e-5      # reference cosmology used in the earlier rounds
EPLANCK = 1.2209e28        # eV
ARCSEC = math.pi/180/3600

INPUTS = [
    ('GRB_Z', 0.903, '', 'GRB 090510 redshift 0.903 +- 0.003', 'looked up', 'https://www.openu.ac.il/personal_sites/yoni-granot/papers/GRB090510_Nature.pdf'),
    ('GRB_E', 31e9, 'eV', 'highest-energy photon, 31 GeV (1 sigma 27.97-36.32 GeV), detected 0.829 s after the trigger', 'looked up',
     'https://www.openu.ac.il/personal_sites/yoni-granot/papers/GRB090510_Nature.pdf'),
    ('GRB_LAG', 0.859, 's', 'the 31 GeV photon is at most 859 ms after the onset of any emission (most conservative row of the paper; gives M_QG > 1.19 M_Planck)',
     'looked up', 'https://arxiv.org/pdf/1002.2863'),
    ('GRB_LAG_SLOPE', 0.030, 's/GeV', 'lag analysis: |dt/dE| < 30 ms/GeV (gives M_QG > 1.22 M_Planck)', 'looked up', 'https://arxiv.org/pdf/1002.2863'),
    ('GRB_MEV_WIDTH', 0.1, 's', 'width used for the keV-MeV structure: seven GBM pulses inside a main episode that starts ~0.5 s and ends ~1 s '
     'after the trigger; 0.1 s is my reading of that (pulse widths themselves were not looked up)', 'looked up (pulses), my reading (0.1 s)',
     'https://arxiv.org/pdf/1002.3377'),
    ('FIRAS_Y', 15e-6, '', 'FIRAS |y| < 15e-6 (95% CL)', 'looked up', 'https://www.arxiv.org/abs/astro-ph/9605054'),
    ('FIRAS_MU', 9e-5, '', 'FIRAS |mu| < 9e-5 (95% CL)', 'looked up', 'https://www.arxiv.org/abs/astro-ph/9605054'),
    ('FIRAS_RMS', 50e-6, '', 'FIRAS rms deviation from a blackbody < 50 ppm of the peak brightness', 'looked up', 'https://www.arxiv.org/abs/astro-ph/9605054'),
    ('FIRAS_BAND', (2.27, 21.33), '1/cm', 'FIRAS low-frequency channel range used for the rms', 'recalled', ''),
    ('QSO_Z', 7.084, '', 'ULAS J1120+0641, z = 7.084; Chandra finds a point-like source within 0.5 arcsec of the quasar, 1 sigma position '
     'uncertainty 0.4 arcsec', 'looked up', 'https://arxiv.org/pdf/1311.1686'),
    ('QSO_RES', 0.5, 'arcsec', 'radius used for "still a point source at the quasar position" (same paper)', 'looked up', 'https://arxiv.org/pdf/1311.1686'),
    ('QSO_SPEC', 150, 'counts', 'XMM-Newton: 150 counts, 0.3-10 keV observed; spectrum indistinguishable from lower-redshift quasars', 'looked up',
     'https://arxiv.org/abs/1401.7223v2'),
    ('ISL_MIN', 52e-6, 'm', 'upper end of the blur length used in Plan D (Newton 1/r^2 verified down to 52 um)', 'from sim_burns/window.py (looked up there)',
     'https://arxiv.org/pdf/2002.11761'),
]
V = {k: v for (k, v, *_r) in INPUTS}


def Ez(z, rad=0.0):
    return np.sqrt(OM*(1 + z)**3 + rad*(1 + z)**4 + 1 - OM - rad)


def chi_over_c(z, rad=0.0):
    """comoving distance / c  [s]"""
    return quad(lambda x: 1/Ez(x, rad), 0, z, limit=200)[0]/H0


class Source:
    """Kick geometry for a source at redshift zs.  k = 1: regime P (kicks uniform in comoving distance);
    k = 2: regime G (density ~ (1+z))."""
    def __init__(self, zs, k):
        self.zs, self.k = zs, k
        zz = np.linspace(0, zs, 4001)
        chi = np.concatenate([[0], np.cumsum(0.5*(1/Ez(zz[1:]) + 1/Ez(zz[:-1]))*np.diff(zz))])/H0
        self.chi_s = chi[-1]                              # s
        self.u = chi/chi[-1]; self.z = zz
        dens = (1 + zz)**(k - 1)                          # kicks per unit comoving distance (shape)
        cum = np.concatenate([[0], np.cumsum(0.5*(dens[1:] + dens[:-1])*np.diff(self.u))])
        self.norm = cum[-1]                               # Int_0^1 (1+z)^(k-1) du
        self.cdf = cum/cum[-1]

    def kicks(self, n, rng):
        """n kicks: positions u in (0,1) (0 = observer) and 2D deflections in units of theta0 = q c / E_obs."""
        u = np.interp(rng.random(n), self.cdf, self.u)
        z = np.interp(u, self.u, self.z)
        a = rng.standard_normal((n, 2))/np.sqrt(3.0)/(1 + z)[:, None]
        return u, a

    def sample(self, n, nph, rng):
        """nph photons with exactly n kicks each: (tau, offset^2) in units of (chi_s theta0^2) and theta0^2.
        Path from the observer: slope x'(u) = theta_obs - sum_{u_i < u} a_i with x(1) = 0."""
        tau = np.empty(nph); off2 = np.empty(nph)
        for j in range(nph):
            u, a = self.kicks(n, rng)
            o = np.argsort(u); u = u[o]; a = a[o]
            th = (a*(1 - u)[:, None]).sum(0)
            slopes = th[None, :] - np.concatenate([np.zeros((1, 2)), np.cumsum(a, 0)])      # n+1 segments
            seg = np.diff(np.concatenate([[0.0], u, [1.0]]))
            tau[j] = 0.5*((slopes**2).sum(1)*seg).sum()
            off2[j] = th@th
        return tau, off2


NGRID = np.unique(np.round(np.geomspace(1, 3000, 34)).astype(int))


class Table:
    """P(tau <= x | n) and P(offset^2 <= y | n) from Monte Carlo, n on a log grid; n > 3000 by scaling."""
    def __init__(self, src, nph, rng):
        self.src = src
        self.tau, self.off = {}, {}
        for n in NGRID:
            m = nph if n <= 300 else max(400, nph*300//n)
            t, o = src.sample(int(n), m, rng)
            self.tau[int(n)] = np.sort(t); self.off[int(n)] = np.sort(o)

    def _cdf(self, store, n, x):
        if n > NGRID[-1]:
            return self._cdf(store, int(NGRID[-1]), x*NGRID[-1]/n)        # sums of many kicks scale with n
        i = np.searchsorted(NGRID, n)
        lo = int(NGRID[max(i - 1, 0)]) if NGRID[i] != n else int(n); hi = int(NGRID[i])
        def one(k, xx):
            s = store[k]; return np.searchsorted(s, xx, side='right')/len(s)
        if lo == hi:
            return one(lo, x)
        w = (math.log(n) - math.log(lo))/(math.log(hi) - math.log(lo))
        return (1 - w)*one(lo, x*lo/n) + w*one(hi, x*hi/n)

    def prob(self, store, mu, x):
        """Poisson average over the number of kicks (mean mu) of P(quantity <= x)."""
        if mu <= 0:
            return 1.0
        if mu > 60:
            return self._cdf(store, mu, x)
        p = math.exp(-mu); tot = p; term = p
        for n in range(1, int(mu + 12*math.sqrt(mu) + 12)):
            term *= mu/n
            if term > 1e-14:
                tot += term*self._cdf(store, n, x)
        return min(tot, 1.0)

    def p_delay(self, mu, x):
        return self.prob(self.tau, mu, x)

    def p_offset(self, mu, y):
        return self.prob(self.off, mu, y)


def kicks_mean(regime, rate, E0, src):
    """expected number of informative burns on the way; rate = s1 (P) or lambda (G)."""
    if regime == 'P':
        return rate*(E0/M0C2)*src.chi_s
    return rate*(E0/M0C2)**2*src.chi_s*src.norm


# ------------------------------------------------------------------------------------------- CMB
def planck_moments():
    x = np.linspace(1e-3, 40, 40000); n = x**2/np.expm1(x)
    I = lambda f: np.trapezoid(f, x)
    return x, n, I


def cmb_limits(regime, R0):
    """Largest rate (s1 or lambda) allowed by each CMB effect at blur length R0.  Returns dict name -> limit."""
    qc = HBARC/R0
    out = {}
    # (i) after recombination: kicks with q c > photon energy remove the photon from the spectrum
    nu = np.linspace(V['FIRAS_BAND'][0], V['FIRAS_BAND'][1], 43)            # 1/cm
    x = nu*1.23984e-4/KT0                                                    # h c nu / kT
    B = x**3/np.expm1(x); Bpk = (lambda xx: (xx**3/np.expm1(xx)).max())(np.linspace(0.1, 10, 20000))
    E0 = x*KT0
    zz = np.linspace(0, 1100, 22001); dchi = 1/Ez(zz, OR)/H0                # d(chi/c)/dz
    rem = np.empty_like(x); dif = np.empty_like(x)
    for i, e in enumerate(E0):
        big = qc > e*(1 + zz)                                               # the kick exceeds the photon's momentum
        w = (e/M0C2)**(1 if regime == 'P' else 2)*(1 + zz)**(0 if regime == 'P' else 1)   # kicks per unit rate per unit chi/c
        rem[i] = np.trapezoid(w*dchi*big, zz)
        dif[i] = np.trapezoid(w*dchi*(~big)*(qc/(e*(1 + zz)))**2/3.0, zz)   # sum of (dE/E)^2 for small kicks
    # distortion per unit rate: dI/B_peak = -rem(x) B(x)/Bpk ; project out a temperature shift
    d = -rem*B/Bpk; tshift = x*np.exp(x)/np.expm1(x)*B/Bpk
    resid = d - tshift*(d@tshift)/(tshift@tshift)
    rms = math.sqrt(np.mean(resid**2))
    out['CMB photons knocked out (FIRAS rms)'] = V['FIRAS_RMS']/rms if rms > 0 else math.inf
    ymax = 0.5*dif.max()
    out['CMB energy diffusion (y)'] = V['FIRAS_Y']/ymax if ymax > 0 else math.inf
    # (ii) before recombination: energy handed to the photon gas, thermalised into y (1100 < z < 5e4) or mu (5e4 < z < 2e6)
    xs, n, I = planck_moments()
    def inj(z1, z2):
        zs = np.geomspace(z1, z2, 400); tot = np.zeros_like(zs)
        for j, z in enumerate(zs):
            e = xs*KT0*(1 + z)
            dE = np.where(qc < e, qc*qc/(3*e), qc)                           # mean energy gain per kick
            if regime == 'P':
                tot[j] = I(n*e*dE)/I(n*e)/M0C2                               # (d rho/dt)/rho per unit s1
            else:
                tot[j] = I(n*e*e*dE)/I(n*e)/M0C2**2
        return np.trapezoid(tot/((1 + zs)*H0*Ez(zs, OR)), zs)
    out['energy injected at 1100 < z < 5e4 (y)'] = V['FIRAS_Y']/(0.25*inj(1100, 5e4))
    out['energy injected at 5e4 < z < 2e6 (mu)'] = V['FIRAS_MU']/(1.4*inj(5e4, 2e6))
    return out


def main():
    rng = np.random.default_rng(TH.I4_SEED_BASE)
    out = {'inputs': [dict(name=n, value=v, unit=u, what=w, status=st, source=src) for (n, v, u, w, st, src) in INPUTS]}
    win = json.load(open(os.path.join(ROOT, '..', 'sim_burns', 'results', 'window.json')))

    # ---------------------------------------------------------------- 1. Monte Carlo check of the delay formula
    say("== 1. geometric delay from random kicks: Monte Carlo against D theta^2 / 12 c ==")
    flat = Source(1e-4, 1)
    chk = []
    for n in (1, 10, 200):
        tau, off2 = flat.sample(n, 6000 if n < 100 else 1500, rng)
        pred = n*(2/3)/12                      # theta_tot^2 = n <|a|^2> = n 2/3 ; mean delay = D theta_tot^2/12c
        se = tau.std()/math.sqrt(len(tau))
        chk.append(dict(n=n, mean=float(tau.mean()), pred=pred, ratio=float(tau.mean()/pred), se_ratio=float(se/pred),
                        sd_over_mean=float(tau.std()/tau.mean()), offset2_mean=float(off2.mean()), offset2_pred=n*(2/3)/3))
        say(f"   {n:4d} kicks, flat space: mean delay / (D theta_tot^2/12c) = {tau.mean()/pred:.3f} +- {se/pred:.3f};  sd/mean of the delay = {tau.std()/tau.mean():.2f};"
            f"  mean image offset^2 / (theta_tot^2/3) = {off2.mean()/(n*2/9):.3f}")
    ok = all(abs(c['ratio'] - 1) <= max(TH.I1_DELAY_MC_TOL, 4*c['se_ratio']) for c in chk)
    say(f"   pre-registered check (within {TH.I1_DELAY_MC_TOL:.0%}): {'PASS' if ok else 'FAIL'}.  The plan's D theta^2/6c is twice the mean for paths pinned at both ends.")
    out['delay_mc'] = dict(rows=chk, ok=bool(ok))

    # ---------------------------------------------------------------- 2. sources and tables
    srcs = {('P', 'grb'): Source(V['GRB_Z'], 1), ('G', 'grb'): Source(V['GRB_Z'], 2),
            ('P', 'qso'): Source(V['QSO_Z'], 1), ('G', 'qso'): Source(V['QSO_Z'], 2)}
    tabs = {k: Table(s, 1500, rng) for k, s in srcs.items()}
    g, q = srcs[('P', 'grb')], srcs[('P', 'qso')]
    say("\n== 2. numbers of kicks (regime P; multiply s1) ==")
    say(f"   GRB 090510 (z = {V['GRB_Z']}): comoving distance/c = {g.chi_s:.3e} s;  kicks = s1 x {kicks_mean('P', 1, 1e6, g):.3e} (1 MeV), s1 x {kicks_mean('P', 1, V['GRB_E'], g):.3e} (31 GeV)")
    say(f"   quasar (z = {V['QSO_Z']}): comoving distance/c = {q.chi_s:.3e} s;  kicks = s1 x {kicks_mean('P', 1, 2e3, q):.3e} (2 keV observed)")
    for nm, s1 in (("Plan D lower edge, own-burn noise", win['window_P'][0]['lo']), ("Plan D lower edge, other mass only", win['window_P'][0]['lo_other_mass_only'])):
        say(f"   at s1 = {s1:.2e} /s ({nm}): 2 keV quasar photon {kicks_mean('P', s1, 2e3, q):.3g} kicks (unkicked share {math.exp(-kicks_mean('P', s1, 2e3, q)):.3g}); "
            f"31 GeV photon {kicks_mean('P', s1, V['GRB_E'], g):.3g} kicks; 1 MeV photon {kicks_mean('P', s1, 1e6, g):.3g} kicks")
    out['kicks_per_unit_rate'] = dict(P=dict(grb_1MeV=kicks_mean('P', 1, 1e6, g), grb_31GeV=kicks_mean('P', 1, V['GRB_E'], g), qso_2keV=kicks_mean('P', 1, 2e3, q)),
                                      G=dict(grb_1MeV=kicks_mean('G', 1, 1e6, srcs[('G', 'grb')]), grb_31GeV=kicks_mean('G', 1, V['GRB_E'], srcs[('G', 'grb')]),
                                             qso_2keV=kicks_mean('G', 1, 2e3, srcs[('G', 'qso')])),
                                      chi_grb_s=g.chi_s, chi_qso_s=q.chi_s)

    # ---------------------------------------------------------------- 3. chromatic delay
    K = quad(lambda x: (1 + x)/Ez(x), 0, V['GRB_Z'])[0]/H0
    dv = V['GRB_LAG']/K
    eqg = V['GRB_E']/dv
    say("\n== 3. chromatic delay (if a photon waits for T in proportion to its cost) ==")
    say(f"   lag <= {V['GRB_LAG']} s over Int (1+z) dt = {K:.3e} s  ->  |dv/c| <= {dv:.2e} at 31 GeV (plan value {TH.I1_CHROMATIC:g});"
        f"  energy scale >= {eqg:.3e} eV = {eqg/EPLANCK:.2f} E_Planck (paper, its own cosmology: 1.19)")
    say(f"   lag-analysis row (30 ms/GeV): |dv/c| <= {0.030*31/K:.2e} would follow if it applied at 31 GeV; the paper quotes 1.22 E_Planck for it")
    say(f"   with the photon's 1-sigma lower energy 27.97 GeV instead of 31 GeV: {27.97e9/dv/EPLANCK:.2f} E_Planck")
    say(f"   reading for the model: if the share of unfunded ticks is E / E_T, the T supplied to a cell per tick must be worth at least {eqg/EPLANCK:.2f} Planck energies")
    out['chromatic'] = dict(K_s=K, dv_over_c=dv, E_scale_eV=eqg, E_scale_planck=eqg/EPLANCK)

    # ---------------------------------------------------------------- 4. the map
    lR = np.arange(-10, -3.49, 0.125); R0s = 10.0**lR
    grids = {'P': np.arange(-22, -1.99, 0.125), 'G': np.arange(-36, -7.99, 0.125)}
    wkey = {'P': 'window_P', 'G': 'window_G'}
    res = {}
    for reg in 'PG':
        lr = grids[reg]; rates = 10.0**lr
        wl = np.array([w['R0'] for w in win[wkey[reg]]])
        lo = np.interp(lR, np.log10(wl), np.log10([w['lo'] for w in win[wkey[reg]]]))
        hi = np.interp(lR, np.log10(wl), np.log10([w['hi'] for w in win[wkey[reg]]]))
        lo2 = np.interp(lR, np.log10(wl), np.log10([w['lo_other_mass_only'] for w in win[wkey[reg]]])) if reg == 'P' else None
        tg, tq = tabs[(reg, 'grb')], tabs[(reg, 'qso')]
        sg, sq = srcs[(reg, 'grb')], srcs[(reg, 'qso')]
        P31 = np.ones((len(lR), len(lr))); PMeV = np.ones_like(P31); Pq = np.ones_like(P31); PBand = np.ones_like(P31)
        cmb = []
        for i, R0 in enumerate(R0s):
            qc = HBARC/R0
            cmb.append(cmb_limits(reg, R0))
            for j, rate in enumerate(rates):
                th0 = qc/V['GRB_E']; mu = kicks_mean(reg, rate, V['GRB_E'], sg)
                P31[i, j] = tg.p_delay(mu, V['GRB_LAG']/(sg.chi_s*th0*th0))
                worst = 1.0
                for E in (1e5, 1e6, 1e7):
                    th0 = qc/E; mu = kicks_mean(reg, rate, E, sg)
                    pe = tg.p_delay(mu, V['GRB_MEV_WIDTH']/(sg.chi_s*th0*th0))
                    if E == 1e6:
                        PMeV[i, j] = pe          # the pre-registered criterion: ~MeV photons
                    worst = min(worst, pe)
                PBand[i, j] = worst              # stricter reading (0.1, 1 and 10 MeV), reported, not used for the map
                th0 = qc/2e3; mu = kicks_mean(reg, rate, 2e3, sq)
                Pq[i, j] = tq.p_offset(mu, (V['QSO_RES']*ARCSEC/th0)**2)
        cmb_lim = np.array([min(c.values()) for c in cmb])
        ex = {'GRB 090510, 31 GeV photon late': P31 < TH.I1_GRB_31GEV_PMIN,
              'GRB 090510, MeV pulses smeared': PMeV < TH.I1_GRB_MEV_ONTIME_MIN,
              'z = 7.08 quasar not a point source': Pq < TH.I1_XRAY_CORE_MIN,
              'CMB spectrum (FIRAS)': np.log10(rates)[None, :] > np.log10(cmb_lim)[:, None]}
        any_ex = np.zeros_like(P31, bool)
        for m in ex.values():
            any_ex |= m
        inD = (lr[None, :] >= lo[:, None]) & (lr[None, :] <= hi[:, None]) & (lR[:, None] <= math.log10(V['ISL_MIN']) + 1e-9)
        inD2 = (lr[None, :] >= lo2[:, None]) & (lr[None, :] <= hi[:, None]) & (lR[:, None] <= math.log10(V['ISL_MIN']) + 1e-9) if reg == 'P' else None
        left = inD & ~any_ex
        left2 = inD2 & ~any_ex if reg == 'P' else None
        cell = 0.125*0.125
        res[reg] = dict(lR=lR, lr=lr, lo=lo, hi=hi, lo2=lo2, ex=ex, any=any_ex, inD=inD, left=left, inD2=inD2, left2=left2, P31=P31, PMeV=PMeV, Pq=Pq, cmb=cmb)
        name = 's1' if reg == 'P' else 'lambda'
        say(f"\n== 4{'ab'['PG'.index(reg)]}. regime {reg}: allowed {name} against blur length R0 ==")
        say(f"   area of the Plan D window on this grid: {inD.sum()*cell:.1f} square decades; left after the photon data: {left.sum()*cell:.1f}"
            + (f";  with the weaker lower edge (other mass only): {inD2.sum()*cell:.1f} -> {left2.sum()*cell:.1f}" if reg == 'P' else ''))
        for nm, m in ex.items():
            say(f"   {nm:36s}: removes {(inD & m).sum()*cell:6.1f} square decades of the Plan D window" + (f" ({(inD2 & m).sum()*cell:6.1f} of the wider one)" if reg == 'P' else ''))
        say(f"   R0 [m]     Plan D window {name} [1/s]        upper limits from photons: 31 GeV | MeV pulses | quasar | CMB        -> allowed range after this round")
        rows = []
        strict = PBand < TH.I1_GRB_MEV_ONTIME_MIN
        say(f"   (stricter reading of the pulse criterion, worst of 0.1, 1 and 10 MeV: would leave {(left & ~strict).sum()*cell:.1f} square decades"
            + (f", {(left2 & ~strict).sum()*cell:.1f} with the wider edge)" if reg == 'P' else ')'))
        out_strict = float((left & ~strict).sum()*cell), (float((left2 & ~strict).sum()*cell) if reg == 'P' else None)
        for R0 in (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 10**-4.375):
            i = int(np.argmin(abs(lR - math.log10(R0))))
            def first(mask):
                jj = np.where(mask[i])[0]; return 10**lr[jj[0]] if len(jj) else math.inf
            lims = [first(ex['GRB 090510, 31 GeV photon late']), first(ex['GRB 090510, MeV pulses smeared']),
                    first(ex['z = 7.08 quasar not a point source']), cmb_lim[i]]
            jj = np.where(left[i])[0]
            rng_txt = f"{10**lr[jj[0]]:.1e} .. {10**lr[jj[-1]]:.1e} ({(len(jj))*0.125:.1f} decades)" if len(jj) else "CLOSED"
            if reg == 'P':
                j2 = np.where(left2[i])[0]
                rng_txt += " | wider edge: " + (f"{10**lr[j2[0]]:.1e} .. {10**lr[j2[-1]]:.1e} ({len(j2)*0.125:.1f} decades)" if len(j2) else "CLOSED")
            rows.append(dict(R0=R0, planD_lo=10**lo[i], planD_hi=10**hi[i], planD_lo_other=(10**lo2[i] if reg == 'P' else None),
                             lim_31GeV=lims[0], lim_MeV=lims[1], lim_quasar=lims[2], lim_cmb=lims[3], cmb_detail=cmb[i],
                             allowed=[10**lr[jj[0]], 10**lr[jj[-1]]] if len(jj) else None,
                             allowed_wider=([10**lr[j2[0]], 10**lr[j2[-1]]] if (reg == 'P' and len(j2)) else None)))
            say(f"   {R0:7.0e}   {10**lo[i]:.1e} .. {10**hi[i]:.1e}" + (f" (or from {10**lo2[i]:.1e})" if reg == 'P' else '               ')
                + f"   {lims[0]:.1e} | {lims[1]:.1e} | {lims[2]:.1e} | {lims[3]:.1e}   -> {rng_txt}")
        out['regime_' + reg] = dict(rows=rows, area_planD=float(inD.sum()*cell), area_left=float(left.sum()*cell),
                                    area_planD_wider=(float(inD2.sum()*cell) if reg == 'P' else None),
                                    area_left_wider=(float(left2.sum()*cell) if reg == 'P' else None),
                                    removed={nm: float((inD & m).sum()*cell) for nm, m in ex.items()}, area_left_strict_pulse_reading=out_strict)
    # CMB detail at 1e-7
    i7 = int(np.argmin(abs(lR + 7)))
    for reg in 'PG':
        say(f"   CMB limits at R0 = 1e-7 m, regime {reg}: " + "; ".join(f"{k} {v:.2e}" for k, v in res[reg]['cmb'][i7].items()))
    out['runtime_s'] = time.time() - T0
    say(f"\nruntime {out['runtime_s']:.0f} s")
    json.dump(out, open(os.path.join(ROOT, 'results', 'item1.json'), 'w'), indent=1, default=float)
    open(os.path.join(ROOT, 'results', 'item1.txt'), 'w').write('\n'.join(LINES) + '\n')
    np.savez(os.path.join(ROOT, 'results', 'item1_map.npz'), lR=lR,
             **{f'{reg}_{k}': np.asarray(res[reg][k], float) for reg in 'PG' for k in ('lr', 'lo', 'hi', 'any', 'inD', 'left', 'P31', 'PMeV', 'Pq')},
             P_lo2=res['P']['lo2'], P_left2=res['P']['left2'].astype(float),
             **{f'{reg}_ex{n}': np.asarray(m, float) for reg in 'PG' for n, m in enumerate(res[reg]['ex'].values())},
             **{f'{reg}_cmb': np.array([min(c.values()) for c in res[reg]['cmb']]) for reg in 'PG'})
    open(os.path.join(ROOT, 'results', 'timing.txt'), 'a').write(f"item1 photon_map.py {out['runtime_s']:.0f} s\n")


if __name__ == '__main__':
    main()
