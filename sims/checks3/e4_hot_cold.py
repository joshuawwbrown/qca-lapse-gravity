# Experiment 4: under linkage rule 1 (a cell's T spending ~ what it holds), how much more does a hot body pull?
# The T sink of a body is the sum of its cells' spending, and the far pull is linear in the sink, so
#     (pull hot)/(pull cold) - 1 = (spending hot)/(spending cold) - 1.
# GR: active mass of a body in equilibrium = total energy / c^2, so the answer must be E_thermal/(M c^2).
import numpy as np
rng = np.random.default_rng(3)
c = 299792458.0; kB = 1.380649e-23; u = 1.66053907e-27; h = 6.62607015e-34; G = 6.674e-11
print(f"reference: Earth warmed by 1000 K at c_p = 1000 J/kg/K: E_th/(M c^2) = {1000*1000/c**2:.3e}")
# --- Monte Carlo: classical harmonic solid (iron atoms) and a monatomic ideal gas, thermal equilibrium at temperature T
def sample(m, T, n, solid=True):
    v = rng.normal(scale=np.sqrt(kB*T/m), size=(n, 3)); b2 = (v*v).sum(1)/c**2
    g = 1/np.sqrt(1 - b2)
    gm1 = b2/(np.sqrt(1 - b2)*(1 + np.sqrt(1 - b2)))            # gamma - 1 without cancellation
    ke = gm1                                                    # kinetic energy / m c^2
    inv = -gm1/g                                                # 1/gamma - 1
    # potential energy of a harmonic site: (1/2) k x^2 per axis, Boltzmann-distributed -> (1/2) kB T * chi^2_3
    pe = 0.5*kB*T*(rng.normal(size=(n, 3))**2).sum(1)/(m*c*c) if solid else np.zeros(n)
    return ke.mean(), inv.mean(), pe.mean()
m = 55.845*u; T = 1000.0; n = 4_000_000
print(f"\nMonte Carlo, {n} iron atoms at {T:.0f} K (classical): fractional change of the body's T spending, for four cost rules")
print("                                         harmonic solid                      monatomic ideal gas")
rows = {}
for solid in (True, False):
    ke, inv, pe = sample(m, T, n, solid); eth = ke + pe
    rows[solid] = dict(eth=eth, A=inv, B=ke, C=eth)
lab = dict(A="A. Compton ticks, time-dilated (m/gamma)  ", B="B. rest + kinetic energy of packets (gamma m)", C="C. total energy incl. interaction energy   ")
print(f"   thermal energy / M c^2 (GR needs this)   {rows[True]['eth']:+.4e}                         {rows[False]['eth']:+.4e}")
for k in "ABC":
    print(f"   {lab[k]} {rows[True][k]:+.4e}  = {rows[True][k]/rows[True]['eth']:+.3f} x GR      {rows[False][k]:+.4e}  = {rows[False][k]/rows[False]['eth']:+.3f} x GR")
print(f"   analytic for the solid: 3 kB T/(m c^2) = {3*kB*T/(m*c*c):.4e}, half kinetic and half potential (equipartition)")
scale = 1.113e-11/rows[True]['eth']
print(f"\nscaled to the Earth +1000 K reference (1.11e-11 if GR): rule A {rows[True]['A']*scale:+.2e}, rule B {rows[True]['B']*scale:+.2e}, rule C {rows[True]['C']*scale:+.2e}")
# --- D. counting operations: one unit per Compton tick plus one unit per cell hop
lP = 1.616e-35; lamC = h/(m*c); vth = np.sqrt(3*kB*T/m)
print(f"\nD. one T unit per hop as well as per Compton tick, cell = Planck length: hops per tick = (v/c)(lambda_C/cell)")
print(f"   iron atom: lambda_C = {lamC:.2e} m, thermal speed {vth:.0f} m/s -> {vth/c*lamC/lP:.1e} hops per tick; at 370 km/s (CMB frame) {370e3/c*lamC/lP:.1e}")
print(f"   so hopping must cost essentially nothing, or the pull depends on absolute speed by a factor ~1e12-1e15")
# --- what rule B gets wrong in ordinary matter: interaction (binding) energy
BE = dict(Al27=8.3316, Fe56=8.7903)     # nuclear binding energy per nucleon, MeV (standard mass-table values, from memory)
d = (BE['Fe56'] - BE['Al27'])/931.494
print(f"\nrule B (no interaction energy) and composition: nuclear binding per nucleon Al-27 {BE['Al27']} MeV, Fe-56 {BE['Fe56']} MeV")
print(f"   -> active mass per unit inertial mass would differ between Al and Fe by {d:.1e}")
print(f"   lunar-laser-ranging bound on that difference (Bartlett & Van Buren 1986): 4e-12; a 2023 reanalysis quotes 3.9e-14  [values from memory]")
# --- side check: if spending is throttled by the local clock rate (rate ~ 1 + Phi/c^2), self-gravity is counted twice
N = 200000; r = np.linspace(0, 1, N + 1)[1:]; dr = r[1] - r[0]            # uniform sphere, G = M = R = 1
rho = 3/(4*np.pi); phi = -(3 - r*r)/2
I = (4*np.pi*r*r*rho*phi).sum()*dr
print(f"\nuniform sphere: integral(rho Phi) dV = {I:.4f} G M^2/R = {I/(-0.6):.3f} x the gravitational binding energy (-3/5 G M^2/R)")
ME, RE = 5.972e24, 6.371e6
print(f"   Earth: binding energy / M c^2 = {0.6*G*ME/(RE*c*c):.2e}; a rate-throttled sink loses twice that, GR loses once")
