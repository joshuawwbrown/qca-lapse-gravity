"""Part 2 analysis: tables and plot from out/part2.json.  Usage: python3 analyse_part2.py"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import plotstyle
from plotstyle import plt, SERIES, INK2

OUT = os.path.join(HERE, "..", "out"); PLOTS = os.path.join(HERE, "..", "plots")
res = json.load(open(f"{OUT}/part2.json"))


def group(model, rule, c2=1.0, rate=1e-3):
    g = {}
    for r in res:
        if r["model"] == model and r["rule"] == rule and r["c2"] == c2 and r["rate"] == rate:
            g.setdefault(r["wavelength"], []).append(r["checkpoints"])
    return dict(sorted(g.items()))


def stat(runs, idx, key):
    v = np.array([c[idx][key] for c in runs if key in c[idx]])
    return (float(v.mean()), float(v.std())) if len(v) else (float("nan"), float("nan"))


def predicted_noise(wavelength, A):
    """Copy rule = each start cell becomes a run of identical cells with a geometric length (mean A).  The phase then
    random-walks: a Lorentzian line of half-width (1 - 1/A) pi / wavelength (in units of k0/A).  Share outside +-50%:"""
    g = np.pi * (1 - 1 / A) / wavelength
    return 1 - 2 / np.pi * np.arctan(0.5 / g)


summary = {"tables": {}, "fits": {}}
for model, rule in (("transport", "copy"), ("transport", "lin"), ("transport", "share"), ("schrod", "copy")):
    g = group(model, rule)
    rows = []
    print(f"\n{model}, rule {rule}, split rate 1e-3 per cell per tick (mean over seeds; seeds per wavelength: {[len(v) for v in g.values()]}; A = growth factor)")
    print("  wavelength | k A/k0 at A=e, e^2 (sd over seeds) | line width at e^2 | scattered share at A=e, e^2 | predicted (copy) | scattered in 2nd e-fold | backward share at e^2")
    for L, runs in g.items():
        A1, A2 = stat(runs, 4, "A")[0], stat(runs, 8, "A")[0]
        k1, k2 = stat(runs, 4, "k_ratio"), stat(runs, 8, "k_ratio")
        n1, n2 = stat(runs, 4, "noise")[0], stat(runs, 8, "noise")[0]
        row = {"wavelength": L, "A1": A1, "A2": A2, "k_ratio_e": k1[0], "k_ratio_e_sd": k1[1], "k_ratio_e2": k2[0], "k_ratio_e2_sd": k2[1], "width_e2": stat(runs, 8, "width")[0],
               "n_seeds": len(runs), "k_ratio_e2_se": k2[1] / np.sqrt(len(runs)), "noise_e": n1, "noise_e2": n2, "noise_second_efold": n2 - n1, "pred_e": float(predicted_noise(L, A1)), "pred_e2": float(predicted_noise(L, A2)),
               "back_e2": stat(runs, 8, "back")[0], "surv_e2": stat(runs, 8, "surv")[0]}
        rows.append(row)
        print("  %10d | %.4f (%.4f), %.4f (%.4f) | %.4f | %.4f, %.4f | %.4f, %.4f | %.4f | %.2e" % (
            L, k1[0], k1[1], k2[0], k2[1], row["width_e2"], n1, n2, row["pred_e"], row["pred_e2"], row["noise_second_efold"], row["back_e2"]))
    summary["tables"][f"{model}_{rule}"] = rows
    Ls = np.array([r["wavelength"] for r in rows], float)
    for key in ("noise_e", "noise_e2"):
        sl = np.polyfit(np.log(Ls[Ls >= 32]), np.log([r[key] for r in rows if r["wavelength"] >= 32]), 1)
        summary["fits"][f"{model}_{rule}_{key}_slope_vs_wavelength"] = float(sl[0])
    print("  power law for wavelengths >= 32 cells: scattered share ~ wavelength^%.2f at A = e, ^%.2f at A = e^2" % (
        summary["fits"][f"{model}_{rule}_noise_e_slope_vs_wavelength"], summary["fits"][f"{model}_{rule}_noise_e2_slope_vs_wavelength"]))

print("\ndependence on the split rate (wavelength 32 cells, rule copy), at A = e^2:")
summary["rate"] = []
for model in ("transport", "schrod"):
    for rate in (1e-2, 1e-3, 3e-4):
        g = group(model, "copy", rate=rate)
        if 32 in g:
            row = {"model": model, "rate": rate, "k_ratio": stat(g[32], 8, "k_ratio")[0], "noise": stat(g[32], 8, "noise")[0], "back": stat(g[32], 8, "back")[0]}
            summary["rate"].append(row)
            print("  %-9s rate %.0e: k A/k0 %.4f, scattered share %.4f, backward share %.2e" % (model, rate, row["k_ratio"], row["noise"], row["back"]))
g = group("schrod", "share")
if 32 in g:
    summary["schrod_share_32"] = {"noise_e2": stat(g[32], 8, "noise")[0], "k_ratio_e2": stat(g[32], 8, "k_ratio")[0]}
    print("  schrod, rule share (amplitude / sqrt 2 to each half): scattered share %.4f, k A/k0 %.4f" % (summary["schrod_share_32"]["noise_e2"], summary["schrod_share_32"]["k_ratio_e2"]))

print("\nsecond-order wave equation (field and its previous value both copied): growth of the total norm, sum of u^2")
summary["leapfrog"] = []
for r in res:
    if r["model"] == "leapfrog":
        c = r["checkpoints"]
        row = {"wavelength": r["wavelength"], "c2": r["c2"], "rule": r["rule"], "rate": r["rate"], "seed": r["seed"],
               "growth": [(x["A"], x.get("growth")) for x in c], "noise_e2": c[-1].get("noise"), "back_e2": c[-1].get("back"), "surv_e2": c[-1].get("surv")}
        summary["leapfrog"].append(row)
        print("  wavelength %3d c2 %.1f rule %-4s rate %.0e seed %d: norm x %.3g at A = %.2f, x %.3g at A = %.2f (a perfectly stretched wave: x A); coherent part x %.3g; scattered %.3f, backward %.3f" % (
            r["wavelength"], r["c2"], r["rule"], r["rate"], r["seed"], c[4]["growth"], c[4]["A"], c[-1]["growth"], c[-1]["A"], c[-1]["surv"] * c[-1]["A"], c[-1]["noise"], c[-1]["back"]))
json.dump(summary, open(f"{OUT}/part2_summary.json", "w"), indent=1)

plotstyle.apply()
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
g = group("transport", "copy")
for i, L in enumerate((8, 32, 128, 512)):
    A = np.mean([[c["A"] for c in run] for run in g[L]], axis=0); k = np.array([[c["k_ratio"] for c in run] for run in g[L]])
    ax[0].errorbar(A, k.mean(0), k.std(0), fmt="o-", color=SERIES[i], label=f"wavelength {L} cells", capsize=2)
ax[0].axhline(1, color=INK2, lw=1); ax[0].set_ylim(0.9, 1.1); ax[0].set_xscale("log")
ax[0].set_xlabel("growth factor A"); ax[0].set_ylabel("wavenumber x A / start wavenumber"); ax[0].set_title("Stretching: wavenumber falls as 1/A"); ax[0].legend()
for i, (model, rule, lab) in enumerate((("transport", "copy", "one hop per tick, copy"), ("transport", "lin", "one hop per tick, interpolate"),
                                        ("transport", "share", "one hop per tick, share"), ("schrod", "copy", "hopping wave, copy"))):
    t = summary["tables"][f"{model}_{rule}"]
    ax[1].loglog([r["wavelength"] for r in t], [r["noise_e2"] for r in t], "o-", color=SERIES[i], label=lab)
Ls = np.geomspace(8, 512, 50); ax[1].loglog(Ls, predicted_noise(Ls, np.exp(2)), color=INK2, lw=1, ls="--", label="phase random walk (copy), no free parameter")
ax[1].set_xlabel("wavelength at start (cells)"); ax[1].set_ylabel("share of the wave outside the coherent peak"); ax[1].set_title("Scattered share after two e-folds of growth"); ax[1].legend()
k = 0
for r in summary["leapfrog"]:
    if r["seed"] == 1 and r["rule"] == "copy" and r["rate"] == 1e-3 and r["wavelength"] in (16, 256):
        ax[2].semilogy([a for a, gr in r["growth"]], [gr for a, gr in r["growth"]], "o-", color=SERIES[k], label=f"c$^2$ = {r['c2']:g}, wavelength {r['wavelength']}"); k += 1
A = np.linspace(1, 7.4, 20); ax[2].semilogy(A, A, color=INK2, lw=1, ls="--", label="perfectly stretched wave (x A)")
ax[2].set_xlabel("growth factor A"); ax[2].set_ylabel("total norm / start"); ax[2].set_title("Second-order wave, both time levels copied: runaway"); ax[2].legend(loc="center right")
plt.tight_layout(); plt.savefig(f"{PLOTS}/part2_wave_on_chain.png"); plt.close()
print("\nplot: part2_wave_on_chain.png")
