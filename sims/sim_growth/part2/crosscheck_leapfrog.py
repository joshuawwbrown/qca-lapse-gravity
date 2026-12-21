"""Independent numpy re-implementation of the second-order (leapfrog) wave on a growing chain, to check that the
blow-up seen with chain.c for c2 = 1 and rule = copy is not a bug in the C code.  Prints the growth of sum(u^2)."""
import numpy as np


def run(c2, lam, ticks=2000, M0=8192, wavelength=32, seed=1):
    rng = np.random.default_rng(seed)
    x = np.arange(M0); k0 = 2 * np.pi / wavelength
    u = np.exp(-((x - M0 / 2) ** 2) / (4 * 512.0 ** 2)) * np.cos(k0 * (x - M0 / 2))
    k = 2 * np.pi * np.fft.fftfreq(M0); w = 2 * np.arcsin(np.sqrt(c2) * np.abs(np.sin(k / 2)))
    uo = np.fft.ifft(np.fft.fft(u) * np.exp(1j * np.sign(k) * w)).real
    n0 = (u ** 2).sum(); out = []
    for t in range(1, ticks + 1):
        if lam > 0:
            rep = 1 + (rng.random(len(u)) < lam)          # copy rule: a splitting cell appears twice, with both time levels
            u, uo = np.repeat(u, rep), np.repeat(uo, rep)
        u, uo = 2 * u - uo + c2 * (np.roll(u, 1) + np.roll(u, -1) - 2 * u), u
        if t % (ticks // 4) == 0:
            out.append((len(u) / M0, (u ** 2).sum() / n0))
    return out


for c2, lam in ((1.0, 0.0), (1.0, 1e-3), (0.5, 1e-3)):
    print(f"c2 = {c2}, split rate {lam}: " + ", ".join(f"A = {a:.2f}: norm x {g:.3g}" for a, g in run(c2, lam)))
