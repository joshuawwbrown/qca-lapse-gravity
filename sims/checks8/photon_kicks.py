# tiny check: photon kicks under "informative burn rate = s1 * E/m0c^2, kick = hbar/R0" (regime P) over cosmological paths
import numpy as np
from scipy.integrate import quad
hbar_c=1.9733e-7  # eV m
m0=931.5e6; H0=67.4/3.0857e19; Om=0.3
E=lambda z: np.sqrt(Om*(1+z)**3+1-Om)
def I1(z): return quad(lambda x:1/E(x),0,z)[0]/H0             # Int (1+z) dt  [s]  (energy-weighted time)
def Dc(z): return I1(z)                                       # comoving distance / c  [s]
for name,z,Es in (("GRB 090510-like z=0.9",0.903,(1e5,1e6,1e9)),("quasar z=6",6.0,(1e3,7e3)),("CMB z=1100",1100.,(6.3e-4,))):
    T=I1(z)
    for Eobs in Es:
        for s1,lab in ((5.71e-12,"s1 min (LPF self)"),(9.4e-16,"s1 min (other mass only)")):
            n=s1*Eobs/m0*T
            for R0 in (1e-7,5e-5):
                kick=hbar_c/R0
                # angular kicks: each at z' deflects by kick/(Eobs(1+z')); weight ~ 1/E(z') dz'; use <1/(1+z')^2> over the kick distribution
                w=quad(lambda x:1/E(x)/(1+x)**2,0,z)[0]/quad(lambda x:1/E(x),0,z)[0]
                th2=n*(2/3)*(kick/Eobs)**2*w
                delay=Dc(z)*th2/6                       # order-of-magnitude geometric delay
                print(f"{name:22s} E={Eobs:8.3g} eV {lab:26s} R0={R0:.0e}: kicks n={n:9.3g}, unkicked {np.exp(-n):8.2e}, kick/E={kick/Eobs:8.2e}, theta_rms={np.sqrt(th2)*206265:9.3g} arcsec, delay~{delay:9.3g} s")
print("regime G, R0=1e-7, rate = lambda (E/m0)^2: z=0.9, n at 1 GeV, 1 MeV for lambda=1.6e-23, 5.2e-13:")
T=I1(0.903)
for lam in (1.6e-23,5.2e-13):
    print("  lambda",lam, [f"{lam*(Eo/m0)**2*T*(1.9**1):.3g}" for Eo in (1e9,1e6)])
