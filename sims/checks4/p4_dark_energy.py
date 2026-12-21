# Part 4.  Dark energy options in the substrate model: what expansion history does each give?
#
# Bookkeeping used throughout (homogeneous universe; follows from the packet rules already adopted):
#   * A(t)  = linear cell count between two comoving points (grows only if cells are created);
#   * f(t)  = mean funding fraction.  Clocks tick at rate f, rulers span f x (their length) cells, so
#         observed scale factor  a = A / f ,   observed (proper) time  d tau = f dt ,   1 + z = a_now / a_then
#     (crest counting: light crosses cells at speed f^2, so a wave train keeps its length in cells unless cells are inserted).
#   -> "expansion" can come from new cells (A up) or from a falling T level (f down).  Both are followed below.
#   * equation of state read off the history:  w_tot = -1 - (2/3) dlnH/dlna.
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
E_lcdm = lambda z, Om=0.3: np.sqrt(Om*(1 + z)**3 + 1 - Om)

def history(rhs, y0, T, n=4000):
    """y = (ln A, level n); returns a, H (per unit proper time), w_tot along the run"""
    s = solve_ivp(rhs, [0, T], y0, method='LSODA', rtol=1e-10, atol=1e-13, dense_output=True)
    t = np.linspace(0, T, n); lnA, lev = s.sol(t); a = np.exp(lnA)/lev
    dlna_dt = np.gradient(np.log(a), t); H = dlna_dt/lev
    w = -1 - (2/3)*np.gradient(np.log(H), np.log(a))
    return t, a, lev, H, w
print("A. cell creation fed by T inflow (level reading f = n/n_ref; q = inflow per cell, G = creation rate per cell, m A^-3 = matter's bill per cell)")
print("      dlnA/dt = G/3,   dn/dt = q - G n - m A^-3")
g0 = 3.0
cases = {
 "(i)   G = const x inflow                     ": lambda t, y: [g0/3, g0 - g0*y[1] - 0.2*np.exp(-3*y[0])],
 "(ii)  G ~ local T level                      ": lambda t, y: [g0*y[1]/3, g0 - g0*y[1]**2 - 0.2*np.exp(-3*y[0])],
 "(ii') G ~ starvation (1 - n), no inflow limit ": lambda t, y: [40*g0*(1 - y[1])/3, g0 - 40*g0*(1 - y[1])*y[1] - 0.2*np.exp(-3*y[0])],
}
hist = {}
for name, rhs in cases.items():
    t, a, lev, H, w = history(rhs, [0.0, 0.9], 6.0); hist[name] = (a, H, w)
    i1 = np.searchsorted(a, a[0]*3); i2 = np.searchsorted(a, a[0]*30); i3 = -5
    sl = np.polyfit(np.log(a[i2:i3]), np.log(np.abs(w[i2:i3] + 1) + 1e-300), 1)[0]
    print(f"   {name}: w_tot = {w[i1]:+.4f} after 3x growth, {w[i2]:+.5f} after 30x, {w[i3]:+.2e}+(-1) at the end;  |w+1| decays as a^{sl:.1f}")
print("   -> any rule in which the creation rate per cell settles to a constant gives exact de Sitter (w = -1); the matter bill only leaves a transient ~ a^-3.")
print("      The same holds for T energy that gravitates with constant density per cell (iii): w = -1 by construction.")
print("   But the creation rate does not respond to matter with the right law.  If creation is driven by matter's starvation alone:")
#   pure starvation-driven creation: G = K x deficit, deficit = matter's bill / replenishment ~ rho_m ~ A^-3
t, a, lev, H, w = history(lambda t, y: [0.3*np.exp(-3*y[0])/3, 0.0], [0.0, 1.0], 3000.0)
print(f"      G ~ rho_m only: a ~ t^{np.polyfit(np.log(t[2000:]), np.log(a[2000:]), 1)[0]:.3f}, w_tot = {w[3000]:+.3f}  (stiff, decelerating: not dark energy)")
print("      G = G_Lambda + k rho_m (starvation plus steady inflow): the expansion RATE, not its square, is linear in density: H/H0 = (1-x) + x (1+z)^3")
zs = np.array([0.51, 1.0, 2.33]);
for x in (0.15, 0.068):
    print(f"         x = {x}: H/H0 at z = 0.51, 1.0, 2.33: " + ", ".join(f"{(1-x) + x*(1+z)**3:.2f}" for z in zs) + ";   LCDM (Om = 0.3): " + ", ".join(f"{E_lcdm(z):.2f}" for z in zs))
print("         (x = 0.15 matches the slope today, x = 0.068 matches z = 2.33; neither fits both.  BAO fix H(z)/H0 to a few per cent.)  At z = 1100 it is off by ~1e4.")

print("\nB. no new cells: expansion as a falling T level (a = 1/f).  Uniform drain  dn/dt = -k n^p  (p = 0: constant unseen activity; p = 1: activity ~ level)")
for p in (0, 1, 2, 3.5, 4):
    t, a, lev, H, w = history(lambda t, y, p=p: [0.0, -y[1]**p], [0.0, 1.0], 0.9 if p < 1 else 3.0)
    print(f"   p = {p}: w_tot = {np.median(w[200:-200]):+.3f}   (formula (2p - 7)/3 = {(2*p - 7)/3:+.3f})")
print("   tally reading (f = exp(running sum of the deficit)) with a constant uniform deficit: d ln f/dt = -k  ->  a = e^{kt}, d tau = e^{-kt} dt")
t = np.linspace(0, 3, 3000); a = np.exp(t); H = np.gradient(np.log(a), t)/np.exp(-t); w = -1 - (2/3)*np.gradient(np.log(H), np.log(a))
print(f"      w_tot = {np.median(w[100:-100]):+.3f}  (phantom; a diverges in finite proper time)")
print("   -> an unbalanced uniform drain is not a cosmological constant unless it happens to scale as (level)^2.  Observed: w = -1.03 +- 0.03 (Planck 2018 + BAO + SNe).")

print("\nC. matter + cell creation at a constant rate Hc per cell: shell of cells of radius r enclosing mass M, u = speed of the matter through the cells")
print("      dr/dt = Hc r + u,   du/dt = -GM/r^2 - s Hc u     (s = 1: insertion dilutes a packet's momentum as 1/A, as it stretches light;  s = 0: stored velocity untouched)")
def shell(s, Om0=0.3):
    # units: GM = 1.  integrate from deep matter era; find Hc such that Omega_m = 2GM/(H^2 r^3) = Om0 when read "today"
    def run(Hc):
        r0 = 1e-3; H_i = np.sqrt(2/r0**3 + Hc**2)                # start on the LCDM branch
        rhs = lambda t, y: [Hc*y[0] + y[1], -1/y[0]**2 - s*Hc*y[1]]
        sol = solve_ivp(rhs, [0, 60/Hc], [r0, (H_i - Hc)*r0], method='DOP853', rtol=1e-11, atol=1e-14, dense_output=True)
        return sol, rhs
    sol, rhs = run(1.0)
    tt = np.geomspace(1e-6, sol.t[-1], 20000); r, u = sol.sol(tt); H = (1.0*r + u)/r; Om = 2/(H**2*r**3)
    i0 = np.argmin(np.abs(Om - Om0)); z = r[i0]/r[:i0+1] - 1; E = H[:i0+1]/H[i0]
    return z[::-1], E[::-1], 1.0/H[i0]
res = {}
for s in (1, 0):
    z, E, hc = shell(s); res[s] = (z, E, hc)
    rde = E**2 - 0.3*(1 + z)**3; m = (z > 0.02) & (z < 1.5) & (rde > 0)
    w0 = -1 + np.polyfit(np.log(1 + z[(z < 0.2) & (rde > 0)]), np.log(rde[(z < 0.2) & (rde > 0)]), 1)[0]/3
    def dL(zmax, zz=z, EE=E): g = lambda x: 1/np.interp(x, zz, EE); return (1 + zmax)*quad(g, 0, zmax)[0]
    dmu = [5*np.log10(dL(zq)/((1 + zq)*quad(lambda x: 1/E_lcdm(x), 0, zq)[0])) for zq in (0.5, 1.0)]
    print(f"   s = {s}: Hc/H0 = {hc:.3f};  H/H0 at z = 0.51, 1.0, 2.33: " + ", ".join(f"{np.interp(zq, z, E):.3f}" for zq in zs) + f"  (LCDM: " + ", ".join(f"{E_lcdm(zq):.3f}" for zq in zs) + ")"
          f";  dark part: w0 = {w0:+.3f};  distance modulus - LCDM at z = 0.5, 1: {dmu[0]:+.3f}, {dmu[1]:+.3f} mag")
# bound orbits under insertion
def orbit(s, Hc=1e-4, norb=200):
    rhs = lambda t, y: [Hc*y[0] + y[2], Hc*y[1] + y[3], -y[0]/np.hypot(y[0], y[1])**3 - s*Hc*y[2], -y[1]/np.hypot(y[0], y[1])**3 - s*Hc*y[3]]
    T = 2*np.pi*norb; sol = solve_ivp(rhs, [0, T], [1, 0, 0, 1.0], method='DOP853', rtol=1e-12, atol=1e-14, t_eval=np.linspace(0, T, 4001))
    r = np.hypot(sol.y[0], sol.y[1]); return np.polyfit(sol.t, np.log(r), 1)[0]/Hc
print(f"   bound two-body orbit while cells are inserted at rate Hc: d ln(radius)/dt = {orbit(0):+.3f} Hc for s = 0,  {orbit(1):+.5f} Hc for s = 1")
H0 = 67.4/3.0857e19*3.156e7
print(f"      s = 0: every orbit widens at 2 Hc = {2*res[0][2]*H0:.1e} per year (H0 = {H0:.2e}/yr).  Lunar and planetary ranging allow ~1e-13 per year (the bound on Gdot/G).  Excluded.")
print("      s = 1: the shell equation is exactly Newtonian LCDM (r'' = -GM/r^2 + Hc^2 r), w = -1, bound orbits untouched.")

print("\nD. (iii) size of the energy in the T layer")
rhoL = 0.685*3*(67.4e3/3.0857e22)**2/(8*np.pi*6.674e-11)*2.998e8**2; lP = 1.616e-35; EP = 1.956e9
print(f"   observed dark-energy density {rhoL:.2e} J/m^3;  one Planck energy per Planck-size cell = {EP/lP**3:.1e} J/m^3;  ratio {EP/lP**3/rhoL:.0e}")
print(f"   so a uniform level gravitating at its natural size is excluded by ~123 orders; it must not gravitate at all (in the model only sinks pull), or be tuned.")
print(f"   energy of the currents and gradients round masses ~ |phi| x rho_m c^2 ~ 1e-6 rho_m (galaxies) to 1e-5 (clusters): clusters with matter, dilutes like matter (w ~ 0): not dark energy.")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
zz = np.linspace(0, 2.5, 200); ax[0].plot(zz, E_lcdm(zz), 'k-', label='LCDM, $\\Omega_m$ = 0.3')
ax[0].plot(res[1][0], res[1][1], 'C0--', lw=3, alpha=0.6, label='cell creation, momentum diluted (s = 1)'); ax[0].plot(res[0][0], res[0][1], 'C1-', label='cell creation, stored velocity untouched (s = 0)')
for x, c in ((0.15, 'C2'), (0.068, 'C3')): ax[0].plot(zz, (1 - x) + x*(1 + zz)**3, c + ':', label=f'creation ~ starvation: H linear in density, x = {x}')
ax[0].plot(zz, np.ones_like(zz), 'C4-.', label='creation ~ inflow only (de Sitter)')
ax[0].set_xlim(0, 2.5); ax[0].set_ylim(0.8, 5); ax[0].set_xlabel('redshift z'); ax[0].set_ylabel('H(z)/H0'); ax[0].legend(fontsize=7); ax[0].set_title('expansion histories')
for name, (a, H, w) in hist.items(): ax[1].semilogx(a/a[0], w, label=name.strip())
ax[1].axhline(-1, color='k', lw=0.5); ax[1].set_ylim(-1.6, 0.2); ax[1].set_xlim(1, 1e3); ax[1].set_xlabel('growth of the scale factor since start'); ax[1].set_ylabel('$w_{tot}$'); ax[1].legend(fontsize=7); ax[1].set_title('A: approach to de Sitter when creation is fed by inflow')
plt.tight_layout(); plt.savefig('../checks4/p4_dark_energy.png', dpi=110); print("\nplot: p4_dark_energy.png")
