import numpy as np
from scipy.integrate import solve_ivp
# (1) 1D chain, Schroedinger wave packet (H = 1 - cos k), cells split at rate lam; two insertion rules for the amplitude.
rng = np.random.default_rng(3)
def run(rule, k0=0.3, sig=150.0, M=16384, efolds=1.0, steps=400, evolve=True):
    x = np.arange(M); psi = np.exp(-(x - M/4)**2/(4*sig**2) + 1j*k0*x); psi /= np.linalg.norm(psi)
    lam = efolds/steps; out = []; M0 = M; dt = 1.0
    for s in range(steps + 1):
        if s % (steps//4) == 0:
            F = np.abs(np.fft.fft(psi))**2; F /= F.sum(); kk = 2*np.pi*np.fft.fftfreq(len(psi)); A = len(psi)/M0
            kc = k0/A; coh = F[np.abs(kk - kc) < 0.5*kc].sum()            # norm within +-50 % of the expected (diluted) wavenumber
            kmean = (F*kk)[np.abs(kk - kc) < 0.5*kc].sum()/coh
            out.append((A, kmean*A/k0, 1 - coh))
        if s == steps: break
        split = rng.random(len(psi)) < lam
        rep = np.where(split, 2, 1); amp = np.where(split, 1/np.sqrt(2), 1.0) if rule == "split" else np.ones(len(psi))
        psi = np.repeat(psi*amp, rep)
        if rule == "copy": psi /= np.linalg.norm(psi)                     # global (non-local) renormalisation
        if evolve: psi = np.fft.ifft(np.fft.fft(psi)*np.exp(-1j*(1 - np.cos(2*np.pi*np.fft.fftfreq(len(psi))))*dt))
    return out
for rule in ("copy", "split"):
    print(f"rule '{rule}':  (growth A, <k>*A/k0 in coherent peak [1 = momentum diluted as 1/A, s = 1], fraction of norm scattered out of the peak)")
    print("   " + "  ".join(f"A={a:.2f}: {r:.3f}, {sc:.3f}" for a, r, sc in run(rule)))
# (2) is a 1D bound pair enough to tell s = 0 from s = 1?  spring-bound pair on a growing chain: dr/dt = H r + u, du/dt = -w^2 (r - r0) - s H u
H, w, r0 = 1e-3, 1.0, 1.0
for s in (0, 1):
    sol = solve_ivp(lambda t, y: [H*y[0] + y[1], -w*w*(y[0] - r0) - s*H*y[1]], [0, 2000], [1.05, 0], rtol=1e-10, atol=1e-12, dense_output=True)
    t = np.linspace(0, 2000, 40001); r = sol.sol(t)[0]; n = len(t)//10
    amp = [np.ptp(r[i*n:(i+1)*n])/2 for i in range(10)]; mid = [(r[i*n:(i+1)*n].max() + r[i*n:(i+1)*n].min())/2 for i in range(10)]
    print(f"spring pair, s={s}: mean separation {mid[0]:.5f} -> {mid[-1]:.5f} (no secular widening);  amplitude growth rate {np.polyfit(t[n//2::n][:10], np.log(amp), 1)[0]/H:+.3f} H")
