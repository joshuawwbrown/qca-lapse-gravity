"""Part 2: a wave packet on a growing 1D chain.  Runs chain.c over wavelengths, growth rates, wave models and
insertion rules, analyses each checkpoint in Fourier space and writes out/part2.json.

Per checkpoint (growth A = cells now / cells at start; "coherent peak" = forward modes with k within +-50% of k0/A):
  k_ratio  = <k> A / k0 in the coherent peak       (1 = wavenumber stretched exactly as 1/A)
  width    = rms spread of k in the peak / (k0/A)  (line width; the start value is the packet's own width)
  surv     = (norm in the coherent peak) / (its start value x the factor a perfectly stretched wave would have)
  noise    = share of the present norm that is outside the coherent peak (the "scattered fraction")
  back     = share of the present norm that moves backwards (schrod: k < 0; leapfrog: left-movers)
  growth   = total norm now / total norm at start
Norm = sum over cells of |amplitude|^2.  A perfectly stretched wave has norm x A under copy and lin, x 1 under share.
"""
import json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
TMP = os.path.join(OUT, "chain_tmp")
EFOLDS, NCHECK, THETA = 2.0, 8, 0.5


def leap_omega(k, c2):
    return 2 * np.arcsin(np.sqrt(c2) * np.abs(np.sin(k / 2)))


def spectrum(model, s0, s1, c2):
    """Returns k, forward power, backward power (per mode, normalised so that the sum is sum |amplitude|^2)."""
    M = len(s0)
    k = 2 * np.pi * np.fft.fftfreq(M)
    if model == "transport":                       # real right-moving field: both signs of k carry the same forward wave
        p = np.abs(np.fft.fft(s0)) ** 2 / M
        return np.abs(k), p, np.zeros(M)
    if model == "schrod":
        p = np.abs(np.fft.fft(s0 + 1j * s1)) ** 2 / M
        return np.abs(k), np.where(k > 0, p, 0.0), np.where(k > 0, 0.0, p)
    U, Uo = np.fft.fft(s0), np.fft.fft(s1)         # leapfrog: split each mode into right- and left-movers
    w = leap_omega(k, c2); s = np.sign(k)
    den = np.exp(1j * s * w) - np.exp(-1j * s * w)
    ok = np.abs(den) > 1e-6
    R = np.zeros(M, complex)
    R[ok] = (Uo[ok] - U[ok] * np.exp(-1j * s[ok] * w[ok])) / den[ok]
    L = np.where(ok, U - R, U)
    return np.abs(k), np.abs(R) ** 2 / M, np.abs(L) ** 2 / M


def packet(model, M0, lam_cells, sigma, c2):
    x = np.arange(M0); k0 = 2 * np.pi / lam_cells
    env = np.exp(-((x - M0 / 2) ** 2) / (4 * sigma ** 2))
    if model == "schrod":
        psi = env * np.exp(1j * k0 * (x - M0 / 2)); return psi.real.copy(), psi.imag.copy(), k0
    u = env * np.cos(k0 * (x - M0 / 2))
    if model == "transport":
        return u, np.zeros(M0), k0
    k = 2 * np.pi * np.fft.fftfreq(M0)             # leapfrog: the same right-moving packet one tick earlier
    return u, np.fft.ifft(np.fft.fft(u) * np.exp(1j * np.sign(k) * leap_omega(k, c2))).real, k0


def run(model, lam_cells, rate, rule, c2, seed):
    sigma = max(8 * lam_cells, 2048)             # wide packet: keeps the shot noise of its own stretch near 1%
    M0 = max(1 << int(np.ceil(np.log2(12 * sigma))), 1 << 15)
    s0, s1, k0 = packet(model, M0, lam_cells, sigma, c2)
    tag = f"{TMP}/{model}_L{lam_cells}_r{rate}_{rule}_c{c2}_s{seed}"
    with open(tag + ".init", "wb") as f:
        np.array([M0], dtype=np.int64).tofile(f); s0.tofile(f); s1.tofile(f)
    ticks = int(round(EFOLDS / rate / NCHECK)) * NCHECK
    subprocess.run([f"{HERE}/chain", tag + ".init", tag, f"model={model}", f"lambda={rate}", f"ticks={ticks}", f"ncheck={NCHECK}",
                    f"rule={rule}", f"c2={c2}", f"theta={THETA}", f"seed={seed}"], check=True)
    rows = []
    for n in range(NCHECK + 1):
        with open(f"{tag}_{n}.bin", "rb") as f:
            tick, M = np.fromfile(f, dtype=np.int64, count=2)
            s0 = np.fromfile(f, dtype=np.float64, count=M); s1 = np.fromfile(f, dtype=np.float64, count=M)
        os.remove(f"{tag}_{n}.bin")
        A = M / M0
        k, pf, pb = spectrum(model, s0, s1, c2)
        tot = pf.sum() + pb.sum()
        if not np.isfinite(tot):
            rows.append({"tick": int(tick), "A": float(A), "overflow": True}); continue
        win = np.abs(k - k0 / A) < 0.5 * k0 / A
        coh = pf[win].sum(); km = (k * pf)[win].sum() / coh
        rows.append({"tick": int(tick), "A": float(A), "k_ratio": float(km * A / k0), "width": float(np.sqrt(((k - km) ** 2 * pf)[win].sum() / coh) * A / k0),
                     "coh": float(coh), "total": float(tot), "noise": float(1 - coh / tot), "back": float(pb.sum() / tot)})
    os.remove(tag + ".init")
    for r in rows:
        if "coh" in r:
            ideal = 1.0 if rule == "share" else r["A"]
            r["surv"] = r["coh"] / (ideal * rows[0]["coh"]); r["growth"] = r["total"] / rows[0]["total"]
    return {"model": model, "wavelength": lam_cells, "rate": rate, "rule": rule, "c2": c2, "seed": seed, "M0": M0, "sigma": sigma, "checkpoints": rows}


GRID = []
for L in (8, 16, 32, 64, 128, 256, 512):
    for rule in ("copy", "lin", "share"):
        GRID += [("transport", L, 1e-3, rule, 1.0, s) for s in (1, 2, 3)]
for L in (8, 32, 128, 512):                                  # the hopping wave costs a linear solve per tick: fewer cases
    GRID += [("schrod", L, 1e-3, "copy", 1.0, s) for s in (1, 2)]
for rate in (1e-2, 3e-4):
    GRID += [("schrod", 32, rate, "copy", 1.0, s) for s in (1, 2)]
    GRID += [("transport", 32, rate, "copy", 1.0, s) for s in (1, 2, 3)]
GRID += [("schrod", 32, 1e-3, "share", 1.0, s) for s in (1, 2)]
for L in (16, 256):
    GRID += [("leapfrog", L, 1e-3, "copy", 1.0, s) for s in (1, 2)]
    GRID += [("leapfrog", L, 1e-3, "copy", 0.5, s) for s in (1, 2)]
GRID += [("leapfrog", 64, 1e-3, "lin", 1.0, 1)]
# more realisations of the cheapest case, to pin the stretch law below the 1% shot noise of a single packet
EXTRA = [("transport", L, 1e-3, "copy", 1.0, s) for L in (32, 128) for s in range(4, 25)]

if __name__ == "__main__":
    os.makedirs(TMP, exist_ok=True)
    t0 = time.time(); res = []
    todo = GRID + EXTRA
    if sys.argv[1:] == ["extra"]:                    # add the EXTRA runs to an existing result file
        res = json.load(open(f"{OUT}/part2.json")); todo = EXTRA
    for g in todo:
        res.append(run(*g)); c = res[-1]["checkpoints"][-1]
        msg = "overflow" if "overflow" in c else f"k_ratio {c['k_ratio']:.4f} width {c['width']:.4f} surv {c['surv']:.4f} noise {c['noise']:.3e} back {c['back']:.2e} growth {c['growth']:.3e}"
        print(f"{g[0]:9s} wavelength {g[1]:4d} rate {g[2]:.0e} rule {g[3]:5s} c2 {g[4]} seed {g[5]}: A {c['A']:.2f} {msg}", flush=True)
    json.dump(res, open(f"{OUT}/part2.json", "w"))
    print(f"part 2 done in {time.time() - t0:.0f}s")
