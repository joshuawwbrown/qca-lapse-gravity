"""Part 1 analysis: applies the thresholds in ../thresholds.json to every run, writes out/part1_summary.json,
out/part1_table.md and the Part 1 plots.  Usage: python3 analyse_part1.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import plotstyle
from plotstyle import plt, SERIES, INK2

OUT = os.path.join(HERE, "..", "out"); RES = os.path.join(OUT, "part1"); PLOTS = os.path.join(HERE, "..", "plots")
N0 = 20000
# run -> (label, family whose fresh static graph is the same-N control, branching factor c in CV^2 = c (1 - 1/G) <1/n0>)
RUNS = {
    "pach_main":       ("Pachner: births + valence flips (main rule)", "static_delaunay", 1.0),
    "pach_gen":        ("Pachner, every cell splits once per generation", "static_delaunay", 0.0),
    "pach_noflip":     ("Pachner, births only (no flips)", "static_delaunay", 1.0),
    "pach_bisect_deg": ("Pachner variant: birth cuts a link, valence + degree flips", "static_delaunay", 1.0),
    "pach_bd":         ("Pachner, births and deaths 3:2 (to 16 N0)", "static_delaunay", 5.0),
    "g2":              ("Edge split (G2)", "static_knn", 1.0),
    "g2_gen":          ("Edge split, once per generation", "static_knn", 0.0),
    "g2e":             ("Edge split + degree cap (G2e)", "static_knn", 1.0),
    "knn":             ("Control (a): kNN scaffold, random births", "static_knn", 0.905),
    "knn_gen":         ("Control (a): kNN scaffold, once per generation", "static_knn", 0.0),
    "knn_bd":          ("Control (a): kNN scaffold, births and deaths 3:2", "static_knn", 6.45),
    "static_delaunay": ("Control (b): fresh Poisson-Delaunay, no growth", None, None),
    "static_knn":      ("Control (b): fresh Poisson kNN, no growth", None, None),
}


def load(name):
    p = os.path.join(RES, name + ".jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def d_hausdorff(m):
    V = np.array(m["ball_mean"]); N = m["N"]
    rmax = int(np.where(V <= 0.25 * N)[0][-1]); r1 = int(np.ceil(rmax / 2))
    if rmax < 2 or r1 < 1 or r1 == rmax:
        return float("nan"), rmax
    return float(np.log(V[rmax] / V[r1]) / np.log(rmax / r1)), rmax


def d_spectral(m):
    if "return_prob" not in m:
        return None
    P = np.array(m["return_prob"]); se = np.array(m["return_prob_se"])
    ds = -2 * np.log(P[64] / P[16]) / np.log(4)
    return float(ds), float(2 / np.log(4) * np.hypot(se[64] / P[64], se[16] / P[16]))


def pct(hist, q, skip0=False):
    h = np.array(hist, float)
    if skip0:
        h = h.copy(); h[0] = 0
    c = np.cumsum(h) / h.sum()
    return int(np.searchsorted(c, q))


def long_fraction(hist, thr, skip0=False):
    h = np.array(hist, float)
    return float(h[thr + 1:].sum() / h.sum()) if not skip0 else float(h[max(thr + 1, 1):].sum() / h.sum())


def analyse(name, rows, statics):
    label, fam, cbranch = RUNS[name]
    r0 = rows[0]; d0 = np.array(r0["meas"]["tetrad_dist"], float)
    thr1 = pct(r0["meas"]["detour_edge_hist_0to11"], 0.999) + 1
    thr2 = pct(r0["meas"]["detour_ring_hist_0to11"], 0.999, skip0=True) + 1
    ds0 = d_spectral(r0["meas"])
    snaps = []
    for r in rows:
        m, g = r["meas"], r["gen"]; N = m["N"]
        d = np.array(m["tetrad_dist"], float); d[d < 0] = np.nan
        gr = d / d0
        ideal = (N / N0) ** (1 / 3)
        dh, rmax = d_hausdorff(m)
        s = {"j": r["j"], "N": N, "hop_ratio": float(np.nanmean(gr)), "ideal": float(ideal), "hop_rel": float(np.nanmean(gr) / ideal - 1),
             "pair_ratio_cv": float(np.nanstd(gr) / np.nanmean(gr)), "unreachable_pairs": int(np.isnan(d).sum()),
             "d_H": dh, "rmax": rmax, "ecc": m["ecc_mean"], "deg_mean": m["deg_mean"], "deg_sd": m["deg_sd"], "deg_max": m["deg_max"],
             "components": m["components"],
             "iso_median": float(np.nanmedian([np.sqrt(np.mean((x / x.mean() - 1) ** 2)) for x in gr])),
             "long_D1": long_fraction(m["detour_edge_hist_0to11"], thr1), "long_D2": long_fraction(m["detour_ring_hist_0to11"], thr2, skip0=True),
             "enclosed": float(m["detour_ring_hist_0to11"][0] / sum(m["detour_ring_hist_0to11"]))}
        V = np.array(m["ball_mean"]); cv = np.array(m["ball_cv"]); i = int(np.argmax(V > 1000)) if (V > 1000).any() else len(V) - 1
        s["ball_cv_at_V1000"] = float(cv[i]); s["ball_r_at_V1000"] = i
        sp = d_spectral(m)
        if sp:
            s["d_s"], s["d_s_err"] = sp
        for k in ("val_mean", "val_sd", "val_max", "N3", "n14", "nbisect", "n23", "n32", "deaths", "death_fail", "region_growth_mean", "region_growth_cv", "region_inv_n0",
                  "excess_count_rms", "links", "dropped_links"):
            if k in g:
                s[k] = g[k]
        if "region_growth_cv" in g and cbranch is not None:
            G = g["region_growth_mean"]; s["region_cv_branching_theory"] = float(np.sqrt(cbranch * max(1 - 1 / G, 0) * g["region_inv_n0"]))
        if "dual" in r:
            dd = np.array(r["dual"]["tetrad_dist"], float); s["dual_mean_dist"] = float(dd.mean()); s["dual_d_H"] = d_hausdorff(r["dual"])[0]; s["dual_N"] = r["dual"]["N"]
        if fam and fam in statics:                          # same-N fresh static graph, if one exists (within 5% in N)
            for sr in statics[fam]:
                if abs(sr["meas"]["N"] / N - 1) < 0.05:
                    s["static_d_H"] = d_hausdorff(sr["meas"])[0]; s["static_d_s"] = d_spectral(sr["meas"])[0]
                    s["static_hop"] = float(np.mean(sr["meas"]["tetrad_dist"]))
        snaps.append(s)
    dual0 = snaps[0].get("dual_mean_dist")
    for s in snaps:
        if "dual_mean_dist" in s:
            s["dual_hop_ratio"] = s["dual_mean_dist"] / dual0
    f = snaps[-1]; grown = snaps[1:]
    v = {}
    v["T1_hop"] = {"pass": bool(all(abs(s["hop_rel"]) <= 0.10 for s in grown) and f["unreachable_pairs"] == 0), "final_ratio": f["hop_ratio"], "final_ideal": f["ideal"],
                   "worst_rel": float(max((abs(s["hop_rel"]) for s in grown), default=0.0)), "final_rel": f["hop_rel"]}
    v["T2_dH_abs"] = {"pass": bool(all(2.8 <= s["d_H"] <= 3.2 for s in snaps)), "min": float(min(s["d_H"] for s in snaps)), "max": float(max(s["d_H"] for s in snaps)), "final": f["d_H"]}
    rel = [(s["d_H"] - s["static_d_H"]) for s in snaps if "static_d_H" in s]
    v["T2_dH_rel"] = {"pass": bool(all(abs(x) <= 0.2 for x in rel)) if rel else None, "worst": float(max(rel, key=abs)) if rel else None, "n_compared": len(rel)}
    dsd = [(s["d_s"] - ds0[0]) for s in snaps[1:] if "d_s" in s]
    v["T2_ds"] = {"pass": bool(all(abs(x) <= 0.2 for x in dsd)) if dsd else None, "start": ds0[0], "final": f.get("d_s"), "worst_diff": float(max(dsd, key=abs)) if dsd else None}
    if len(snaps) >= 3:
        one, two = snaps[-2], snaps[-3]
        ok = abs(f["deg_sd"] / one["deg_sd"] - 1) <= 0.10 and f["deg_max"] <= 1.5 * two["deg_max"]
        det = {"deg_sd_final": f["deg_sd"], "deg_sd_prev": one["deg_sd"], "deg_max_final": f["deg_max"], "deg_max_two_back": two["deg_max"], "deg_sd_start": snaps[0]["deg_sd"], "deg_max_start": snaps[0]["deg_max"]}
        if "val_sd" in f:
            ok = ok and abs(f["val_sd"] / one["val_sd"] - 1) <= 0.10 and f["val_max"] <= 1.5 * two["val_max"]
            det.update({"val_sd_final": f["val_sd"], "val_max_final": f["val_max"], "val_max_two_back": two["val_max"]})
        v["T3_stationary"] = {"pass": bool(ok), **det}
    else:
        v["T3_stationary"] = {"pass": None}
    v["T4_isotropy"] = {"pass": bool(f["iso_median"] <= 0.10), "median_rms": f["iso_median"]}
    v["T5_long_links"] = {"pass": bool(all(s["long_D1"] <= 0.01 and s["long_D2"] <= 0.01 for s in snaps)), "thr_D1": thr1, "thr_D2": thr2,
                          "max_long_D1": float(max(s["long_D1"] for s in snaps)), "max_long_D2": float(max(s["long_D2"] for s in snaps)), "final_enclosed": f["enclosed"]}
    core = [v[k]["pass"] for k in ("T1_hop", "T2_ds", "T3_stationary", "T4_isotropy", "T5_long_links")] + [bool(v["T2_dH_abs"]["pass"] or v["T2_dH_rel"]["pass"])]
    v["overall"] = bool(all(bool(x) for x in core))
    return {"run": name, "label": label, "snapshots": snaps, "verdict": v}


def mark(x):
    return "n/a" if x is None else ("PASS" if x else "FAIL")


if __name__ == "__main__":
    data = {n: load(n) for n in RUNS}
    missing = [n for n, d in data.items() if d is None]
    statics = {n: data[n] for n in ("static_delaunay", "static_knn") if data[n]}
    summary = {n: analyse(n, d, statics) for n, d in data.items() if d}
    ex = os.path.join(RES, "explore_variants.json")
    explore = [{"name": e["name"], "hop_ratio_at_8N0": e["hop_ratio"], "deg_sd": e["3"]["deg_sd"] if "3" in e else e[3]["deg_sd"]} for e in json.load(open(ex))] if os.path.exists(ex) else []
    json.dump({"missing_runs": missing, "runs": summary, "explore_variants": explore}, open(os.path.join(OUT, "part1_summary.json"), "w"), indent=1)

    lines = ["| Rule / control | final N | T1 hop growth (ratio vs ideal) | T2 d_H abs (range) | T2 d_H vs static | T2 d_s (start -> end) | T3 stationary (deg sd, max) | T4 isotropy (median rms) | T5 long links | all |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n, a in summary.items():
        v, f = a["verdict"], a["snapshots"][-1]
        t3 = v["T3_stationary"]
        lines.append("| %s | %d | %s (%.2f vs %.2f) | %s (%.2f-%.2f) | %s%s | %s (%.2f -> %s) | %s%s | %s (%.3f) | %s (D1 %.1f%%, D2 %.1f%%) | %s |" % (
            a["label"], f["N"], mark(v["T1_hop"]["pass"]), v["T1_hop"]["final_ratio"], v["T1_hop"]["final_ideal"],
            mark(v["T2_dH_abs"]["pass"]), v["T2_dH_abs"]["min"], v["T2_dH_abs"]["max"],
            mark(v["T2_dH_rel"]["pass"]), "" if v["T2_dH_rel"]["worst"] is None else " (%+.2f)" % v["T2_dH_rel"]["worst"],
            mark(v["T2_ds"]["pass"]), v["T2_ds"]["start"], "n/a" if v["T2_ds"]["final"] is None else "%.2f" % v["T2_ds"]["final"],
            mark(t3["pass"]), "" if t3["pass"] is None else " (sd %.2f -> %.2f, max %d -> %d)" % (t3["deg_sd_start"], t3["deg_sd_final"], t3["deg_max_start"], t3["deg_max_final"]),
            mark(v["T4_isotropy"]["pass"]), v["T4_isotropy"]["median_rms"],
            mark(v["T5_long_links"]["pass"]), 100 * v["T5_long_links"]["max_long_D1"], 100 * v["T5_long_links"]["max_long_D2"],
            mark(v["overall"])))
    open(os.path.join(OUT, "part1_table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if missing:
        print("MISSING RUNS:", missing)

    print("\nper-snapshot detail")
    for n, a in summary.items():
        print(a["label"])
        for s in a["snapshots"]:
            x = "  j=%d N=%-8d hop %.3f (ideal %.3f, %+.0f%%) d_H %.2f ecc %.1f deg %.2f sd %.2f max %d iso %.3f pairCV %.3f ballCV %.3f D2long %.3f encl %.3f" % (
                s["j"], s["N"], s["hop_ratio"], s["ideal"], 100 * s["hop_rel"], s["d_H"], s["ecc"], s["deg_mean"], s["deg_sd"], s["deg_max"], s["iso_median"], s["pair_ratio_cv"],
                s["ball_cv_at_V1000"], s["long_D2"], s["enclosed"])
            if "d_s" in s: x += " d_s %.2f+-%.2f" % (s["d_s"], s["d_s_err"])
            if "static_d_H" in s: x += " [static d_H %.2f d_s %.2f]" % (s["static_d_H"], s["static_d_s"])
            if "val_mean" in s: x += " val %.2f sd %.2f max %d N3/N %.2f" % (s["val_mean"], s["val_sd"], s["val_max"], s["N3"] / s["N"])
            if "dual_hop_ratio" in s: x += " dual: hop %.2f d_H %.2f" % (s["dual_hop_ratio"], s["dual_d_H"])
            if "region_growth_cv" in s: x += " regionCV %.3f (branching %.3f)" % (s["region_growth_cv"], s.get("region_cv_branching_theory", float("nan")))
            if "excess_count_rms" in s: x += " excess count rms %.3f" % s["excess_count_rms"]
            if s.get("deaths"): x += " deaths %d failed %d" % (s["deaths"], s["death_fail"])
            print(x)

    # ------------------------------------------------------------------ plots
    plotstyle.apply()
    panels = [("Pachner rule and variants", ["pach_main", "pach_gen", "pach_noflip", "pach_bisect_deg", "pach_bd"]),
              ("Edge split on a plain graph", ["g2", "g2_gen", "g2e"]),
              ("Controls", ["knn", "knn_gen", "knn_bd", "static_delaunay", "static_knn"])]
    short = {"pach_main": "births + valence flips (main)", "pach_gen": "once per generation", "pach_noflip": "births only", "pach_bisect_deg": "birth cuts a link + degree flips",
             "pach_bd": "births and deaths 3:2", "g2": "edge split (G2)", "g2_gen": "once per generation", "g2e": "with degree cap (G2e)",
             "knn": "kNN scaffold, random births", "knn_gen": "kNN scaffold, once per generation", "knn_bd": "kNN scaffold, births and deaths", "static_delaunay": "fresh Delaunay (no growth)",
             "static_knn": "fresh kNN (no growth)"}

    def grid(key, ylabel, fname, title, ref=None, logy=False, band=None, ylim=None):
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
        for a, (ttl, names) in zip(ax, panels):
            for i, n in enumerate(names):
                if n not in summary: continue
                sn = [s for s in summary[n]["snapshots"] if key in s and s[key] is not None]
                a.plot([s["N"] for s in sn], [s[key] for s in sn], "o-", color=SERIES[i], label=short[n])
            xs = np.geomspace(N0, 1.28e6, 50)
            if ref == "cube":
                a.plot(xs, (xs / N0) ** (1 / 3), color=INK2, lw=1, label="(N/N0)$^{1/3}$, band = within 10%")
                a.fill_between(xs, 0.9 * (xs / N0) ** (1 / 3), 1.1 * (xs / N0) ** (1 / 3), color=INK2, alpha=0.12, lw=0)
            if band:
                a.axhspan(band[0], band[1], color=INK2, alpha=0.12, lw=0, label=band[2])
            a.set_xscale("log"); a.set_xlabel("cells N"); a.set_title(ttl); a.legend(loc="best")
            if logy: a.set_yscale("log")
            if ylim: a.set_ylim(*ylim)
        ax[0].set_ylabel(ylabel); fig.suptitle(title, x=0.01, ha="left", fontsize=11)
        plt.tight_layout(); plt.savefig(os.path.join(PLOTS, fname)); plt.close()

    grid("hop_ratio", "hop distance between landmark cells / start", "part1_distance_vs_size.png",
         "Does creation push old cells apart?  Mean hop distance of 204 landmark pairs as the network grows", ref="cube")
    grid("d_H", "Hausdorff dimension (ball growth)", "part1_dimension_vs_size.png", "Dimension from ball growth as the network grows", band=(2.8, 3.2, "pass band 3 +- 0.2"), ylim=(2, 7))
    grid("deg_max", "largest number of links on one cell", "part1_max_degree_vs_size.png", "Hubs: the largest cell degree as the network grows", logy=True)

    # ball growth at the final snapshot + spectral dimension
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    sel = ["pach_main", "pach_bisect_deg", "g2", "knn", "static_delaunay"]
    for i, n in enumerate(sel):
        if n not in data or not data[n]: continue
        V = np.array(data[n][-1]["meas"]["ball_mean"]); ax[0].loglog(np.arange(1, len(V)), V[1:], color=SERIES[i], label=short[n] if n != "g2" else "edge split (G2)")
    rr = np.arange(2, 60); ax[0].loglog(rr, 8 * rr ** 3.0, color=INK2, lw=1, ls=":", label="slope 3")
    ax[0].set_xlabel("hops r"); ax[0].set_ylabel("cells within r hops"); ax[0].set_title("Ball growth at the final size"); ax[0].legend()
    names = [n for n in ("pach_main", "pach_gen", "pach_noflip", "pach_bisect_deg", "g2", "g2e", "knn", "static_delaunay", "static_knn") if n in summary]
    x = np.arange(len(names)); st = [summary[n]["verdict"]["T2_ds"]["start"] for n in names]; fi = [summary[n]["snapshots"][-1].get("d_s", np.nan) for n in names]
    ax[1].bar(x - 0.2, st, 0.38, color=SERIES[0], label="start"); ax[1].bar(x + 0.2, fi, 0.38, color=SERIES[1], label="final size")
    ax[1].set_xticks(x); ax[1].set_xticklabels([n.replace("_", "\n") for n in names], fontsize=7); ax[1].set_ylabel("spectral dimension (walk times 16 to 64)")
    ax[1].set_title("Spectral dimension, start vs final"); ax[1].set_ylim(0, 3.9); ax[1].legend(loc="upper right", ncol=2); ax[1].grid(axis="x", visible=False)
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "part1_balls_and_spectral.png")); plt.close()
    print("plots: part1_distance_vs_size.png, part1_dimension_vs_size.png, part1_max_degree_vs_size.png, part1_balls_and_spectral.png")
