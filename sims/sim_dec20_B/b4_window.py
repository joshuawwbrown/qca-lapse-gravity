"""Test B4: rule R3 (resolution when keeping two T versions costs too much; Diosi-Penrose shape, rate E_G / (hbar kappa), mass smeared over R0)
against data, as a scan in (kappa, R0).
  E_G = (1/2) G int int d-rho d-rho / |r - r'|  =  (2 G / pi) int_0^inf dk exp(-k^2 R0^2) [N m^2 + M^2 F(kR)^2] (1 - sin(kd)/(kd)),
  F(x) = 3 (sin x - x cos x)/x^3 : a ball of radius R made of N nuclei of mass m (total M), each a Gaussian of width R0, in two places d apart
  (N m^2: each nucleus with itself; M^2 F^2: the ball as a whole; lattice structure ignored).
Inputs: Donadi et al., Nature Physics 17, 74 (2021): R0 > 0.54e-10 m for the parameter-free model (kappa = 1); the scaling of that bound with kappa
(collapse noise ~ 1/kappa, radiation rate ~ 1/(kappa R0^3)) is MINE.  Sodium clusters: > 7000 atoms, > 170 kDa, 133 nm (Pedalino et al., Nature 649,
866 (2026)); 160 m/s (arXiv:2507.21211) through a 2 m interferometer (group web page) -> 12.5 ms (my division).  QGEM: 1e-14 kg, 250 um, 2.5 s
(Bose et al. 2017 as used in REVIEW.md); radius 1 um as in the plan.  Earth heat 47 TW (interesting_findings.md item 5).  The heating formula
P/M = hbar G / (4 sqrt(pi) R0^3 kappa) is recalled, not looked up."""
import math

import numpy as np

import b_lib as B
import b_thresholds as TH
from b_common import Report

R = Report('b4_window')
say = R.say
G, hb, u = B.G, B.hbar, B.u


def E_G(M, Rb, d, m_nuc, R0, coherent_only=False):
    N = M/m_nuc
    k = np.concatenate([[0.0], np.logspace(math.log10(1e-4/max(d, Rb)), math.log10(12.0/min(R0, Rb/50)), 400001)])
    x = k*Rb
    with np.errstate(divide='ignore', invalid='ignore'):
        F = np.where(x > 1e-3, 3*(np.sin(x) - x*np.cos(x))/x**3, 1 - x*x/10)
        sinc = np.where(k*d > 1e-6, np.sin(k*d)/(k*d), 1.0)
    f = np.exp(-(k*R0)**2)*((0.0 if coherent_only else N*m_nuc**2) + M*M*F*F)*(1 - sinc)
    return 2*G/math.pi*float(np.sum(0.5*(f[1:] + f[:-1])*np.diff(k)))


CL = dict(M=1.7e5*u, Rb=4e-9, d=133e-9, m_nuc=22.99*u, t=2.0/160.0)
QG = dict(M=1e-14, Rb=1e-6, d=250e-6, m_nuc=12.0*u, t=2.5)
say("== B4 Diosi-Penrose-type resolution (R3): rates ==")
chk = E_G(1.0, 1.0, 10.0, 1e-3, 1e-6, coherent_only=True)/(G*(6/5 - 1/10))
say(f"   integral check, uniform ball in two places 10 radii apart: E_G / [G M^2 (6/(5R) - 1/d)] = {chk:.5f}")
rc = E_G(CL['M'], CL['Rb'], CL['d'], CL['m_nuc'], 1e-13, coherent_only=True)/hb
rq = E_G(QG['M'], QG['Rb'], QG['d'], QG['m_nuc'], 1e-13, coherent_only=True)/hb
say(f"   sodium cluster as a uniform ball: E_G/hbar = {rc:.3e} /s (registered {TH.DP['cluster_rate'][0]:g} +-25%): {R.check('DP rate of the record cluster', abs(rc/TH.DP['cluster_rate'][0] - 1) <= TH.DP['cluster_rate'][1])}")
say(f"   QGEM mass as a uniform ball: E_G/hbar = {rq:.2f} /s (registered {TH.DP['qgem_rate'][0]:g} +-15%): {R.check('DP rate of the QGEM mass', abs(rq/TH.DP['qgem_rate'][0] - 1) <= TH.DP['qgem_rate'][1])};  "
    f"entanglement survives 2.5 s only if kappa > {rq*QG['t']:.0f} (registered {TH.DP['kappa_gie'][0]:g} +-15%): {R.check('kappa below ~190 kills gravity-mediated entanglement', abs(rq*QG['t']/TH.DP['kappa_gie'][0] - 1) <= TH.DP['kappa_gie'][1])}")
R0s = np.logspace(-15, -3, 49)
rate_c = np.array([E_G(CL['M'], CL['Rb'], CL['d'], CL['m_nuc'], r)/hb for r in R0s])
rate_q = np.array([E_G(QG['M'], QG['Rb'], QG['d'], QG['m_nuc'], r)/hb for r in R0s])
say("   with nuclei resolved (width R0):   R0 (m)   | cluster E_G/hbar (/s) | QGEM E_G/hbar (/s)")
for i in range(0, len(R0s), 4):
    say(f"                                      {R0s[i]:8.1e} | {rate_c[i]:.3e}             | {rate_q[i]:.3e}")
P_earth = 47e12/5.972e24
k_donadi = lambda r: (TH.DP['donadi_R0']/r)**3                    # kappa needed at this R0 so that the radiation stays below the Gran Sasso limit (my scaling)
k_heat = lambda r: hb*G/(4*math.sqrt(math.pi)*r**3*P_earth)       # kappa needed so that the heating of the Earth stays below 47 TW
say("\n== B4 window: kappa must exceed each of these lower bounds; gravity-mediated entanglement (GIE) of the QGEM masses is visible only if kappa > last column ==")
say("     R0 (m)   | Gran Sasso radiation | record cluster keeps fringes | Earth heat 47 TW | => kappa >  | GIE visible if kappa >")
win = []
for i in range(0, len(R0s), 4):
    r = R0s[i]
    lows = (k_donadi(r), rate_c[i]*CL['t'], k_heat(r))
    win.append(dict(R0=r, k_radiation=lows[0], k_cluster=lows[1], k_heat=lows[2], k_min=max(lows), k_gie=rate_q[i]*QG['t']))
    say(f"     {r:8.1e} | {lows[0]:.2e}             | {lows[1]:.2e}                     | {lows[2]:.2e}         | {max(lows):.2e}    | {rate_q[i]*QG['t']:.2e}")
i1 = int(np.argmin(np.abs(R0s - 1e-10)))
r1 = [r for r, q_ in zip(R0s, rate_q) if q_*QG['t'] < 1.0]
say(f"\n   Reading.  kappa = 1 (the parameter-free model): allowed for R0 > {TH.DP['donadi_R0']:g} m, and there the QGEM superposition is resolved in {1/rq*1e3:.0f} ms: NO entanglement,")
say(f"      unless R0 exceeds {r1[0]:.1e} m (first scan point where E_G t / hbar < 1)." if r1 else "      at every R0 of the scan.")
say(f"   The record cluster hardly constrains R3: it only needs kappa > {rate_c[i1]*CL['t']:.1e} at R0 = 1e-10 m.  The radiation bound is the one that bites at small R0.")
say(f"   So R3 has a wide window, and inside it everything with kappa < ~{rq*QG['t']:.0f} (for R0 below the size of the masses) predicts that QGEM sees NO entanglement,")
say("   while kappa >> 190 is indistinguishable from R2 in that experiment.  Resolution does kick: it is momentum diffusion (the radiation and heat columns are its trace).")
R.data.update(cluster_rate_uniform=rc, qgem_rate_uniform=rq, kappa_gie=rq*QG['t'], R0=R0s.tolist(), rate_cluster=rate_c.tolist(), rate_qgem=rate_q.tolist(), window=win,
              cluster_time=CL['t'], R0_gie_kappa1=(r1[0] if r1 else None), integral_check=chk)
R.close()
