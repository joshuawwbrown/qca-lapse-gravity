# Part 5.  Dark-matter candidates the substrate model offers, against a Milky-Way-like rotation curve.
# Baryons: exponential disc 6e10 Msun, scale 3 kpc + bulge 1e10 Msun (Hernquist, 0.6 kpc), spherical approximation.
# In the T layer the pull is the current: (r^2 g)' = 4 pi G r^2 (sink density).  Each candidate changes the sink or the flow law.
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
G = 4.30091e-6; c = 299792.458                     # kpc (km/s)^2 / Msun ; km/s
Md, Rd, Mb, ab = 6e10, 3.0, 1e10, 0.6
Mbar = lambda r: Md*(1 - (1 + r/Rd)*np.exp(-r/Rd)) + Mb*r*r/(r + ab)**2
rho_b = lambda r: Md*np.exp(-r/Rd)/(8*np.pi*Rd**3)*0 + (Md*np.exp(-r/Rd)*r/Rd**2 + 2*Mb*r*ab/(r + ab)**3)/(4*np.pi*r*r)     # dM/dr / 4 pi r^2
r = np.geomspace(0.3, 200, 600); gN = G*Mbar(r)/r**2
curves = {}
curves["baryons only (Newtonian T layer)"] = np.sqrt(gN*r)
# (1) unseen activity proportional to ordinary matter: sink = (1 + k) rho_b -> same shape, larger G
curves["unseen drain ~ baryon density (x 6.4)"] = np.sqrt(6.36*gN*r)
# (2) unseen activity stirred by the flow: extra sink ~ mu |g|
def with_sink(extra, rmax=200):
    rhs = lambda rr, J: [4*np.pi*G*rr*rr*rho_b(rr) + extra(rr, J[0])]
    s = solve_ivp(rhs, [0.01, rmax], [G*Mbar(0.01)], dense_output=True, rtol=1e-10, atol=1e-6); return s.sol(r)[0]
mu = 1/12.0
curves["unseen drain ~ |T current| (1/mu = 12 kpc)"] = np.sqrt(with_sink(lambda rr, J: mu*J)/r)
# (3) energy of the T current itself gravitates: sink density = g^2 / (8 pi G c^2)
Jfe = with_sink(lambda rr, J: J*J/(2*c*c*rr*rr))
curves["T-current energy gravitates"] = np.sqrt(Jfe/r)
# (4) screened pull (Yukawa falloff, range 10 kpc)
lam = 10.0; curves["screened pull (range 10 kpc)"] = np.sqrt(gN*(1 + r/lam)*np.exp(-r/lam)*r)
# (5) nonlinear flow law: links conduct T less well at small current (MOND-like), a0 = 1.2e-10 m/s^2
a0 = 1.2e-10*3.0857e19/1e6                          # (km/s)^2 / kpc
curves["nonlinear flow law, a0 = 1.2e-10 m/s^2"] = np.sqrt(gN*(0.5 + np.sqrt(0.25 + a0/gN))*r)
# (6) a cold population that only draws T (dark packets or small frozen clumps): NFW halo, M200 = 1.3e12 Msun, c = 10
M200, cc = 1.3e12, 10.0; rho_c = 277.5*0.674**2; r200 = (3*M200/(4*np.pi*200*rho_c))**(1/3); rs = r200/cc
Mnfw = lambda x: M200*(np.log(1 + x/rs) - (x/rs)/(1 + x/rs))/(np.log(1 + cc) - cc/(1 + cc))
curves["cold dark packets / frozen clumps (NFW halo)"] = np.sqrt(G*(Mbar(r) + Mnfw(r))/r)
print("circular speed (km/s) at            r =   8     20     50    100 kpc       v(50)/v(8)   (observed: ~230 at 8 kpc, roughly flat to tens of kpc)")
for name, v in curves.items():
    vv = [np.interp(x, r, v) for x in (8, 20, 50, 100)]
    print(f"   {name:46s} " + " ".join(f"{x:6.0f}" for x in vv) + f"          {vv[2]/vv[0]:.2f}")
print(f"\nT-current energy as a mass: extra pull at 50 kpc = {np.interp(50, r, Jfe)/np.interp(50, r, G*Mbar(r)) - 1:.1e} of the baryonic pull  (order (v/c)^2 = {(220/c)**2:.1e}); needed: ~5")
print(f"needed from cosmology: dark/baryon density = 0.1200/0.0224 = {0.1200/0.0224:.2f} (Planck 2018; recalled), i.e. any unseen drain must bill {0.12/0.0224:.1f}x what all ordinary matter does,")
print(f"   sit in halos ~10x larger than the stars (r200 = {r200:.0f} kpc here), and be present and pressureless before recombination.")
print(f"a0 coincidence: c H0 / 2 pi = {2.998e8*67.4e3/3.0857e22/(2*np.pi):.2e} m/s^2 against a0 = 1.2e-10 m/s^2 (cell-creation rate x c is the only such scale the model has)")
print("""
verdicts (rotation curve from the numbers above; the other three tests by what the extra pull is tied to):
   candidate                               flat curves   Bullet Cluster            CMB peaks                 lensing
   uniform unseen drain (vacuum activity)  no (no gradient, or v ~ r)   no         no                        no          RULED OUT
   unseen drain ~ baryons                  no (same shape)   no: pull stays on the gas   no (moves with baryons)   follows gas RULED OUT
   unseen drain ~ |current|                no (runs away)    no                    no                        no          RULED OUT
   T-current / gradient energy             no (1e-6 short)   no                    no                        no          RULED OUT
   free T waves                            no (leave at c)   no                    counts as radiation       no          RULED OUT
   frozen-in circulation of the current    no (fixed to substrate, galaxies move through it)                              RULED OUT
   screened pull                           no (falls faster) no                    no                        no          RULED OUT
   nonlinear flow law (MOND-like)          yes (built in)    no: lensing peaks would sit on the gas (8 sigma offset seen, Clowe et al. 2006)
                                                                                   no third-peak height without cold matter   partly   RULED OUT as the whole answer
   cold dark packets / small frozen clumps yes (halo)        yes (collisionless)   yes if made before recombination   yes   ALLOWED, but it is ordinary cold dark matter: nothing new is predicted
""")
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for name, v in curves.items(): ax.plot(r, v, label=name)
ax.axhspan(210, 240, color='0.88', label='observed, roughly'); ax.set_xscale('log'); ax.set_ylim(0, 420); ax.set_xlim(1, 200)
ax.set_xlabel('radius (kpc)'); ax.set_ylabel('circular speed (km/s)'); ax.legend(fontsize=7); ax.set_title('rotation curve of a Milky-Way-like galaxy under each candidate')
plt.tight_layout(); plt.savefig('../checks4/p5_rotation_curves.png', dpi=110); print("plot: p5_rotation_curves.png")
