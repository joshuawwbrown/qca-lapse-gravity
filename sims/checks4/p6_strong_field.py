# Part 6.  Where the model (clock rate f = exp(-GM/rc^2), hop rate f^2, read in the strong field as it stands) parts from GR:
#     ds^2 = -e^{-2m/r} dt^2 + e^{+2m/r} (dr^2 + r^2 dOmega^2),   m = GM/c^2          ("exponential metric": no horizon)
# against Schwarzschild in isotropic coordinates.  Same first post-Newtonian limit (gamma = beta = 1), different strong field.
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.integrate import quad
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
m = 1.0
mets = {
 'model (exponential)': dict(F=lambda r: np.exp(-2*m/r), H=lambda r: np.exp(2*m/r), rmin=0.3),
 'GR (Schwarzschild) ': dict(F=lambda r: ((1 - m/(2*r))/(1 + m/(2*r)))**2, H=lambda r: (1 + m/(2*r))**4, rmin=0.52),
}
d = lambda fn, r, h=1e-5: (fn(r + h) - fn(r - h))/(2*h)
d2 = lambda fn, r, h=1e-4: (fn(r + h) - 2*fn(r) + fn(r - h))/h**2
out = {}
print("metric                 light ring r (isotropic)   shadow radius b_c   orbital freq. at ring   Lyapunov rate   ISCO r   ISCO freq. M*Omega   binding energy at ISCO")
for name, M in mets.items():
    F, H = M['F'], M['H']; R2 = lambda r: H(r)*r*r
    b = lambda r: np.sqrt(R2(r)/F(r))                                  # impact parameter of a ray whose turning point is r
    rc = minimize_scalar(b, bounds=(M['rmin']*1.5 if 'GR' in name else 0.5, 10), method='bounded', options=dict(xatol=1e-12)).x; bc = b(rc)
    V = lambda r: F(r)/H(r)*(1 - bc*bc*F(r)/R2(r))                      # (dr/dt)^2 for a null ray with b = b_c
    lyap = np.sqrt(d2(V, rc)/2)
    Om2 = lambda r: d(F, r)/d(R2, r)                                    # circular geodesics
    L2 = lambda r: R2(r)**2*Om2(r)/(F(r) - R2(r)*Om2(r))
    ris = minimize_scalar(L2, bounds=(rc*1.3, 20), method='bounded', options=dict(xatol=1e-12)).x
    Eis = F(ris)/np.sqrt(F(ris) - R2(ris)*Om2(ris))
    out[name] = dict(rc=rc, bc=bc, Omc=1/bc, lyap=lyap, ris=ris, Omis=np.sqrt(Om2(ris)), eff=1 - Eis, b=b)
    print(f"{name}        {rc:.4f}                 {bc:.4f}              {1/bc:.5f}             {lyap:.5f}       {ris:.4f}      {np.sqrt(Om2(ris)):.5f}             {1 - Eis:.4f}")
a, g = out['model (exponential)'], out['GR (Schwarzschild) ']
print(f"\nmodel / GR:  shadow size {a['bc']/g['bc']:.4f}  (2e / 3 sqrt 3 = {2*np.e/(3*np.sqrt(3)):.4f});  light-ring frequency (ringdown pitch, eikonal estimate) {a['Omc']/g['Omc']:.4f};"
      f"  ringdown damping rate {a['lyap']/g['lyap']:.4f};  ISCO frequency {a['Omis']/g['Omis']:.4f};  accretion efficiency {a['eff']:.4f} vs {g['eff']:.4f}")
print("   (ringdown numbers are geodesic estimates for a non-rotating body; the model has no strong-field wave equation yet)")
# no horizon: how deep does infalling light/matter get in the age of the universe, and how dim is it from there?
print("\nno horizon, but an effective one: coordinate light speed is c e^{-2m/r}")
for lab, Msun in (("10 solar masses", 10.0), ("Sgr A* (4.3e6 solar masses)", 4.3e6)):
    tm = 4.925e-6*Msun; tH = 4.35e17                                      # m/c in seconds; age of the universe
    f_ = lambda x: quad(lambda r: np.exp(2/r), x, 2.0, limit=200)[0] - tH/tm
    x = brentq(f_, 0.02, 1.9)
    print(f"   {lab}: inward light from the ring reaches only r = {x:.4f} m = m/{1/x:.1f} in 13.8 Gyr; light from there is redshifted by e^(m/r) = {np.exp(1/x):.1e}")
print("   -> for every practical purpose a black object with nothing coming back out, but with a slightly larger light ring.")
print(f"\nmeasured so far: EHT, Sgr A* shadow, fractional deviation from the Schwarzschild size delta = -0.08 +0.09/-0.09 (VLTI mass) or -0.04 +0.09/-0.10 (Keck mass); model: +{a['bc']/g['bc'] - 1:.3f}")
rr = np.linspace(0.35, 8, 800); fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot(rr, a['b'](rr), label='model: f = exp(-m/r)'); r2 = np.linspace(0.55, 8, 800); ax.plot(r2, g['b'](r2), label='GR (Schwarzschild, isotropic r)')
ax.axhline(a['bc'], color='C0', ls=':'); ax.axhline(g['bc'], color='C1', ls=':'); ax.set_ylim(4.5, 9); ax.set_xlabel('closest approach r / m'); ax.set_ylabel('impact parameter b / m')
ax.set_title(f"light ring: minimum of b(r).  shadow {a['bc']:.3f} m vs {g['bc']:.3f} m (+{100*(a['bc']/g['bc'] - 1):.1f}%)"); ax.legend()
plt.tight_layout(); plt.savefig('../checks4/p6_shadow.png', dpi=110); print("plot: p6_shadow.png")
