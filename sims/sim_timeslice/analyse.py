"""Applies thresholds.json to the job outputs in out/jobs/, writes out/results.json and out/tables.md.
Usage: python3 analyse.py        (plots: python3 plots.py)

Estimators T1-T5 are Plan A's (sim_growth/part1/analyse_part1.py), with 16 tetrads and 16 ball centres.
A missing job gives "not done" entries, never a filled-in value.
"""
import json, os
import numpy as np
from frontlib import front_stats, shear, coarsen
from estimators import d_hausdorff, d_spectral, pct, long_fraction, ball_cv_1000

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out"); JOBS = os.path.join(OUT, "jobs")


def J(name):
    p = f"{JOBS}/{name}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def evaluate(snaps, base):
    """snaps: list of (label, N, measure-output) in growth order; base: index of the baseline snapshot.
    'One cycle earlier' = the previous entry of the list."""
    b = snaps[base][2]; Nb = snaps[base][1]
    d0 = np.array(b["tetrad_dist"], float)
    thr1 = pct(b["detour_edge_hist_0to11"], 0.999) + 1; thr2 = pct(b["detour_ring_hist_0to11"], 0.999, skip0=True) + 1
    rows = []
    for lab, N, m in snaps[base:]:
        d = np.array(m["tetrad_dist"], float); d[d < 0] = np.nan; g = d / d0
        cv, r = ball_cv_1000(m)
        rows.append({"label": lab, "N": N, "cells": m["N"], "hop_ratio": float(np.nanmean(g)), "ideal": float((N / Nb) ** (1 / 3)), "unreachable": int(np.isnan(d).sum()),
                     "mean_dist": float(np.nanmean(d)), "d_H": d_hausdorff(m)[0], "d_s": d_spectral(m), "deg_mean": m["deg_mean"], "deg_sd": m["deg_sd"], "deg_max": m["deg_max"],
                     "tetrad_rms_median": float(np.nanmedian([np.sqrt(np.mean((x / x.mean() - 1) ** 2)) for x in g])),
                     "long_D1": long_fraction(m["detour_edge_hist_0to11"], thr1), "long_D2": long_fraction(m["detour_ring_hist_0to11"], thr2, skip0=True),
                     "enclosed_D2": float(m["detour_ring_hist_0to11"][0] / sum(m["detour_ring_hist_0to11"])), "ball_cv": cv, "ball_r": r, "components": m["components"], "ecc": m["ecc_mean"]})
    f, grown = rows[-1], rows[1:]
    for k, r in enumerate(rows):
        r["cycle_factor"] = r["mean_dist"] / rows[k - 1]["mean_dist"] if k else None
    v = {"rows": rows}
    v["T1"] = {"pass": bool(all(abs(r["hop_ratio"] / r["ideal"] - 1) <= 0.10 for r in grown) and all(r["unreachable"] == 0 for r in grown)),
               "final_ratio": f["hop_ratio"], "final_ideal": f["ideal"], "worst_rel": float(max(abs(r["hop_ratio"] / r["ideal"] - 1) for r in grown))}
    v["T2_dH"] = {"pass": bool(all(2.8 <= r["d_H"] <= 3.2 for r in rows)), "min": float(min(r["d_H"] for r in rows)), "max": float(max(r["d_H"] for r in rows)), "final": f["d_H"]}
    v["T2_ds"] = {"pass": bool(abs(f["d_s"] - rows[0]["d_s"]) <= 0.2), "base": rows[0]["d_s"], "final": f["d_s"]}
    one = rows[-2]
    v["T3"] = {"pass": bool(abs(f["deg_sd"] / one["deg_sd"] - 1) <= 0.10 and f["deg_max"] <= 1.5 * one["deg_max"]) if one["deg_sd"] > 0 else bool(f["deg_sd"] == 0 and f["deg_max"] <= 1.5 * one["deg_max"]),
               "sd_before": one["deg_sd"], "sd_final": f["deg_sd"], "max_before": one["deg_max"], "max_final": f["deg_max"]}
    v["T4"] = {"pass": bool(f["tetrad_rms_median"] <= 0.10), "median_rms": f["tetrad_rms_median"]}
    v["T5"] = {"pass": bool(all(r["long_D1"] <= 0.01 and r["long_D2"] <= 0.01 for r in grown)), "worst_D1": float(max(r["long_D1"] for r in grown)), "worst_D2": float(max(r["long_D2"] for r in grown)),
               "enclosed_final": f["enclosed_D2"]}
    v["T6"] = {"pass": bool(f["ball_cv"] <= 1.5 * rows[0]["ball_cv"]), "cv_base": rows[0]["ball_cv"], "cv_final": f["ball_cv"]}
    return v


def both_graphs(snaps_by_graph, base):
    return {g: evaluate(s, base) for g, s in snaps_by_graph.items()}


R = {"not_done": []}


def need(*names):
    js = [J(n) for n in names]
    miss = [n for n, j in zip(names, js) if j is None]
    if miss:
        R["not_done"].append({"jobs": miss})
    return js if not miss else None


# ---------------------------------------------------------------- geometry: rule 1, rule 2, ablations
geo = {}
x = need("grow_p", *[f"meas_p_{i}" for i in range(4)])
if x:
    g, ms = x[0], x[1:]
    sn = {gr: [(f"L{L}", s["tets"], m[gr]) for L, s, m in zip(g["levels"], g["snaps"], ms)] for gr in ("vertex", "dual")}
    geo["rule1_poisson"] = {"desc": "Rule 1, Poisson start pre-subdivided, levels 3 -> 9 (64x; 2.5e7 tetrahedra)", "primary": both_graphs(sn, 1),
                            "from_level0": both_graphs(sn, 0), "euler": [s["euler"] for s in g["snaps"]], "shape_eta_min": [s["shape_eta_min"] for s in g["snaps"]],
                            "refedge_orient_eig": g["snaps"][-1]["refedge_orient_eig"], "max_ring": g["snaps"][-1]["max_ring"], "final_tets": g["snaps"][-1]["tets"]}
x = need("grow_k3", *[f"meas_k3_{i}" for i in (0, 1, 2, 3, 6)])
if x:
    g, ms = x[0], x[1:]; idx = (0, 1, 2, 3, 6)
    sn = {gr: [(f"L{g['levels'][i]}", g["snaps"][i]["tets"], m[gr]) for i, m in zip(idx, ms)] for gr in ("vertex", "dual")}
    geo["rule1_kuhn"] = {"desc": "Rule 1, Kuhn torus, levels 9 -> 18 (512x; 4.2e7 tetrahedra)", "primary": both_graphs(sn, 1), "from_level6": both_graphs(sn, 0),
                         "euler": [s["euler"] for s in g["snaps"]], "shape_eta_min": [s["shape_eta_min"] for s in g["snaps"]], "final_tets": g["snaps"][-1]["tets"]}
x = need("red_poisson")
if x:
    rows = x[0]["rows"]
    geo["rule2_poisson"] = {"desc": "Rule 2 (red, Bey), Poisson start pre-subdivided, 2 red levels (64x; 3.1e6)", "primary": both_graphs({gr: [(f"red{r['level']}", r["tets"], r[gr]) for r in rows] for gr in ("vertex", "dual")}, 0),
                            "final_tets": rows[-1]["tets"]}
x = need("abl_random")
if x:
    a = x[0]
    geo["abl_random"] = {"desc": "Ablation: random refinement edge (no label), 64x", "primary": both_graphs({gr: [(f"{s['tets']/a['snaps'][0]['tets']:.0f}x", s["tets"], m[gr]) for s, m in zip(a["snaps"], a["meas"])] for gr in ("vertex", "dual")}, 0),
                         "euler": [s["euler"] for s in a["snaps"]], "shape_eta_min": [s["shape_eta_min"] for s in a["snaps"]], "shape_eta_mean": [s["shape_eta_mean"] for s in a["snaps"]],
                         "max_ring": a["snaps"][-1]["max_ring"], "gen_range": [a["snaps"][-1]["gen_min"], a["snaps"][-1]["gen_max"]], "final_tets": a["snaps"][-1]["tets"]}
x = need("abl_rawdel")
if x:
    a = x[0]; wc = a["with_closure"]; e = {"desc": "Ablation: raw Delaunay start (no pre-subdivision), labels = global vertex order, 64x",
                                           "hanging_edges_no_closure": [r["hanging_edges"] for r in a["no_closure"]],
                                           "closure": [{k: s.get(k) for k in ("u", "tets", "euler", "max_depth", "max_ring", "own", "forced", "closure_failed", "shape_eta_min")} for s in wc],
                                           "closure_ended": "closure_failed" not in wc[-1]}
    if "with_closure_meas" in a:
        m = a["with_closure_meas"]
        e["primary"] = both_graphs({gr: [(f"L{L}", wc[L]["tets"], m[str(L)][gr]) for L in (0, 3, 6)] for gr in ("vertex", "dual")}, 0)
    e["faces_pair_up_no_closure"] = [r.get("faces_pair_up") for r in a["no_closure"]]
    nc = [r for r in a["no_closure"] if "vertex" in r]
    if len(nc) == 3:
        e["no_closure_vertex"] = evaluate([(f"L{r['level']}", r["tets"], r["vertex"]) for r in nc], 0)
    geo["abl_rawdel"] = e
x = need("abl_pachner")
if x:
    a = x[0]
    geo["abl_pachner"] = {"desc": "Ablation: Plan A's Pachner rule (births + valence flips), 64x cells",
                          "primary": both_graphs({gr: [(f"j{m['j']}", m["vertex"]["N"], m[gr]) for m in a["meas"]] for gr in ("vertex", "dual")}, 0)}
R["geometry"] = geo

# T0 evidence
t0 = {}
for n in ("t0_k3", "t0_p"):
    j = J(n)
    if j:
        t0[n] = {"levels_checked": len(j["snaps"]), "all_euler_zero": all(s["euler"] == 0 for s in j["snaps"]), "all_checked": all(s["checked"] == 1 for s in j["snaps"]),
                 "max_depth": j["snaps"][-1]["max_depth"], "final_tets": j["snaps"][-1]["tets"]}
    else:
        R["not_done"].append({"jobs": [n]})
R["T0_full_check"] = t0
if os.path.exists(f"{OUT}/selftest.log"):
    R["selftest"] = open(f"{OUT}/selftest.log").read().strip().split("\n")

# ---------------------------------------------------------------- hop spheres and wave fronts
def rec_at(w, rec=8):
    for r in w["records"]:
        if r["rec"] == rec:
            return r
    return None


def wave_row(w, a, rec=8, k=8):
    r = rec_at(w, rec)
    if r is None:
        return {"not_done": f"front never reached {rec} sigma"}
    s = front_stats(r, k); rp = rec_at(w, rec - 2)
    out = {"sigma_over_a": w["sigma"] / a, "smooth_steps": w["smooth_steps"], "read_at_sigma": rec, "tick": r["tick"], "radius_over_a": r["mean_r"] / a, "A_raw": s["A_raw"], "A_white": s["A_white"],
           "rms_raw": s["rms_raw"], "rms_white": s["rms_white"], "axis_ratio": s["axis_ratio"], "outside_guard_share": r["outside_guard_share"], "M": s["M"], "A_raw_96bins": front_stats(r, 4)["A_raw"],
           "A_white_96bins": front_stats(r, 4)["A_white"]}
    if rp:
        out["speed_box_per_tick"] = (r["mean_r"] - rp["mean_r"]) / (r["tick"] - rp["tick"])
    return out


def hop_row(h):
    s = [x for x in h["shells"] if x["why"] == "largest inside lim"][-1]
    return {"h": s["h"], "cells_on_shell": s["cells"], "raw_max_over_min": s["raw_max_over_min"], "white_max_over_min": s["white_max_over_min"], "ball_moment_eig_ratio": s["ball_moment_eig_ratio"]}


fr = {"kuhn": {}, "trend_L18": {}}
LV = {3: 15, 4: 16, 5: 17, 6: 18}
for i, L in LV.items():
    for w in ("vg", "dg"):
        j = J(f"fronts_k3_{i}_{w}")
        if j is None:
            R["not_done"].append({"jobs": [f"fronts_k3_{i}_{w}"]}); continue
        fr["kuhn"][f"L{L}_{w}"] = {"hop": hop_row(j["hop"]), "wave": wave_row(j["wave"], j["a"]), "a": j["a"]}
for w in ("vg", "dg"):
    for s in (2, 8):
        j = J(f"fronts_k3_6_{w}_s{s}")
        if j is None:
            R["not_done"].append({"jobs": [f"fronts_k3_6_{w}_s{s}"]}); continue
        fr["trend_L18"][f"{w}_sigma{s}a"] = wave_row(j["wave"], j["a"])
# W3: shear and scalar step between consecutive levels
w3 = {}
for w in ("vg", "dg"):
    for L in (15, 16, 17):
        a, b = fr["kuhn"].get(f"L{L}_{w}"), fr["kuhn"].get(f"L{L+1}_{w}")
        if a and b and "M" in a["wave"] and "M" in b["wave"]:
            w3[f"{w}_L{L}_to_L{L+1}"] = {"shear": shear(a["wave"]["M"], b["wave"]["M"]), "speed_step": a["wave"]["speed_box_per_tick"] / b["wave"]["speed_box_per_tick"],
                                           "hops_per_tick": None}
fr["W3"] = w3
j = J("red_kuhn")
if j:
    fr["rule2_kuhn"] = {w: {"hop": hop_row(j[w]["hop"]), "wave": wave_row(j[w]["wave"], j["a"])} for w in ("vg", "dg")}
else:
    R["not_done"].append({"jobs": ["red_kuhn"]})
j = J("controls")
if j:
    fr["control_cubic"] = {"hop": hop_row(j["hop"]), "wave_sigma4": wave_row(j["wave_sigma4"], 1.0), "wave_sigma2": wave_row(j["wave_sigma2"], 1.0), "wave_sigma2_at16": wave_row(j["wave_sigma2"], 1.0, rec=16),
                           "wave_point_source": {**wave_row(j["wave_point"], 1.0), "sigma_over_a": 0.0, "note": "radius read at 32 lattice units"}}
# Poisson: W2 and T4b
po = {}
for i, L in ((2, 6), (3, 9)):
    for w in ("vg", "dg"):
        j = J(f"fronts_p_{i}_{w}")
        if j is None:
            R["not_done"].append({"jobs": [f"fronts_p_{i}_{w}"]}); continue
        e = {"a": j["a"], "wave_4a": [wave_row(x, j["a"], rec=8 if i == 3 else 6) for x in j["wave_4a"]]}
        if j["wave_8a"]:
            e["wave_8a"] = [wave_row(x, j["a"], rec=6) for x in j["wave_8a"]]
        if j["hop"]:
            hs = []
            for h in j["hop"]:
                big = [s for s in h["shells"] if s["mean_r"] >= 0.3]
                if big:
                    r, d, wt = coarsen(big[0], 4); hs.append({"h": big[0]["h"], "mean_r": big[0]["mean_r"], "max_over_min_96bins": float(r.max() / r.min()), "rms": float(r.std() / r.mean())})
            e["hop_ball_0.3box"] = hs
        po[f"L{L}_{w}"] = e
fr["poisson"] = po
R["fronts"] = fr

# ---------------------------------------------------------------- clocks
def series_stats(name, P0, r, gens=(11, 12)):
    p = f"{OUT}/series_{name}.txt"
    if not os.path.exists(p):
        return None
    d = np.loadtxt(p); S = (lambda u: P0 * u) if r == 1 else (lambda u: P0 * (r ** u - 1) / (r - 1))
    t0_, t1_ = int(np.ceil(S(gens[0]))), int(np.floor(S(gens[1])))
    w = d[(d[:, 0] >= t0_) & (d[:, 0] < t1_)]
    N = w[:, 1]; y = np.log2(N); t = w[:, 0]; res = y - np.polyval(np.polyfit(t, y, 1), t)
    spl = w[:, 5]; order = np.sort(spl)[::-1]; cum = np.cumsum(order) / max(spl.sum(), 1)
    prev = d[d[:, 0] == t0_ - 1][0, 1] if (d[:, 0] == t0_ - 1).any() else N[0]
    ratios = np.concatenate([[N[0] / prev], N[1:] / N[:-1]])
    return {"ticks_in_period": int(len(w)), "N_start": float(prev), "N_end": float(N[-1]), "log2N_ripple_peak_to_peak": float(res.max() - res.min()), "largest_one_tick_ratio": float(ratios.max()),
            "share_of_ticks_holding_90pct_of_splits": float((np.searchsorted(cum, 0.9) + 1) / len(w)), "region_cv_max": float(w[:, 2].max()), "region_cv_mean": float(w[:, 2].mean()),
            "max_generation_spread_all_run": int((d[:, 4] - d[:, 3]).max())}


clock = {}
SPEC = {"sA": ("A: inherited phase", 60, 1.1), "sAconst": ("A, constant schedule", 60, 1.0), "sB": ("B: second child +0.618", 60, 1.1), "sB2": ("B2: second child +0.1", 60, 1.1), "sC": ("C: reset at birth", 60, 1.1)}
for n, (lab, P0, r) in SPEC.items():
    j = J(f"stag_{n}")
    if j is None:
        R["not_done"].append({"jobs": [f"stag_{n}"]}); continue
    f = j["snaps"][-1]; tot = f["own"] + f["forced"]
    e = {"label": lab, "series_last_period": series_stats(n, P0, r), "forced_share": f["forced"] / tot, "forced_before_own_time_share": f["forced_early"] / tot, "forced_early_mean_generations": f["forced_early_mean"],
         "max_closure_depth": f["max_depth"], "max_ring": f["max_ring"],
         "mid_period": {str(u): {"tets": s["tets"], "generations": [s["gen_min"], s["gen_max"]], "cross_generation_face_share": s["cross_gen_face_share"], "region_count_cv": s["region_count_cv"],
                                 "same_generation_components": s["same_gen_components"], "largest_component_share": [s["same_gen_largest"][k] / max(s["gen_counts"][k], 1) for k in range(len(s["gen_counts"]))] if len(s["gen_counts"]) == 2 else None}
                        for u, s in zip(j["snaps_u"], j["snaps"]) if u != int(u)},
         "tets_at_boundaries": {str(u): s["tets"] for u, s in zip(j["snaps_u"], j["snaps"]) if u == int(u)}}
    if "meas" in j:
        e["geometry"] = {u: {g: {"deg_mean": m[g]["deg_mean"], "deg_sd": m[g]["deg_sd"], "deg_max": m[g]["deg_max"], "d_H": d_hausdorff(m[g])[0], "d_s": d_spectral(m[g]), "ball_cv": ball_cv_1000(m[g])[0], "mean_dist": float(np.mean(m[g]["tetrad_dist"]))}
                             for g in ("vertex", "dual")} for u, m in j["meas"].items()}
    for key in ("wave_12.5", "wave_12"):
        if key in j:
            a = j["a_" + key.split("_")[1]]
            e[key] = {w: wave_row(j[key][w], a) for w in ("dg", "vg")}
    clock[n] = e
for n, lab in (("pA", "A on Poisson start"), ("pB", "B on Poisson start")):
    j = J(f"stag_{n}")
    if j is None:
        R["not_done"].append({"jobs": [f"stag_{n}"]}); continue
    f = j["snaps"][-1]; s = j["snaps"][0]; tot = f["own"] + f["forced"]; m = j["meas"]["5.5"]
    clock[n] = {"label": lab, "series_last_period": series_stats(n, 60, 1.1, gens=(5, 6)), "forced_share": f["forced"] / tot, "forced_before_own_time_share": f["forced_early"] / tot, "max_closure_depth": f["max_depth"], "max_ring": f["max_ring"],
                "mid_period": {"5.5": {"tets": s["tets"], "generations": [s["gen_min"], s["gen_max"]], "cross_generation_face_share": s["cross_gen_face_share"], "region_count_cv": s["region_count_cv"]}},
                "tets_at_boundaries": {"6": f["tets"]},
                "geometry": {"5.5": {g: {"deg_mean": m[g]["deg_mean"], "deg_sd": m[g]["deg_sd"], "deg_max": m[g]["deg_max"], "d_H": d_hausdorff(m[g])[0], "ball_cv": ball_cv_1000(m[g])[0]} for g in ("vertex", "dual")}}}
R["clock"] = clock
j = J("explore_big")
if j:
    R["post_hoc_large_start"] = {"points": j["points"], "start_tets": j["start_tets"], "tets_level3": j["snaps"][1]["tets"], "edge_valence_mean": j["edge_valence_mean"], "a": j["a"],
                                 "point_spacing_over_a": j["point_spacing_over_a"], "levels": j["levels"],
                                 "wave_level3": {w: [[{"read_at_sigma": rec["rec"], "radius_in_point_spacings": rec["mean_r"] * j["points"] ** (1 / 3), **{k: v for k, v in front_stats(rec, 8).items() if k != "M"}} for rec in run["records"]]
                                                     for run in runs] for w, runs in j["wave"].items()}}
else:
    R["not_done"].append({"jobs": ["explore_big"]})
if os.path.exists(f"{OUT}/start_info.json"):
    R["start_info"] = json.load(open(f"{OUT}/start_info.json"))
if os.path.exists(f"{OUT}/timing.log"):
    tl = [l.split() for l in open(f"{OUT}/timing.log")]
    R["timing"] = {"jobs": len(tl), "sum_of_job_wall_seconds": float(sum(float(x[-1]) for x in tl if "FAILED" not in x)), "failed": [x[0] for x in tl if "FAILED" in x]}
json.dump(R, open(f"{OUT}/results.json", "w"), indent=1)

# ---------------------------------------------------------------- tables
def pf(x):
    return "n/a" if x is None else ("PASS" if x else "FAIL")


L = ["## Geometry thresholds (primary baselines)", "",
     "| run | graph | T1 hop growth (ratio vs ideal) | T2 d_H (range) | T2 d_s (base -> final) | T3 degree (sd, max: cycle before -> final) | T4 tetrads (median rms) | T5 long links (D1, D2) | T6 ball-count cv (base -> final) |",
     "|---|---|---|---|---|---|---|---|---|"]
for name, e in geo.items():
    if "primary" not in e:
        L.append(f"| {e['desc']} | - | not measured: closure did not end | | | | | | |"); continue
    for g in ("vertex", "dual"):
        v = e["primary"][g]
        L.append(f"| {e['desc']} | {g} | {pf(v['T1']['pass'])} ({v['T1']['final_ratio']:.2f} vs {v['T1']['final_ideal']:.2f}) | {pf(v['T2_dH']['pass'])} ({v['T2_dH']['min']:.2f}-{v['T2_dH']['max']:.2f}) | "
                 f"{pf(v['T2_ds']['pass'])} ({v['T2_ds']['base']:.2f} -> {v['T2_ds']['final']:.2f}) | {pf(v['T3']['pass'])} (sd {v['T3']['sd_before']:.2f} -> {v['T3']['sd_final']:.2f}, max {v['T3']['max_before']} -> {v['T3']['max_final']}) | "
                 f"{pf(v['T4']['pass'])} ({v['T4']['median_rms']:.3f}) | {pf(v['T5']['pass'])} ({100*v['T5']['worst_D1']:.1f}%, {100*v['T5']['worst_D2']:.1f}%) | {pf(v['T6']['pass'])} ({v['T6']['cv_base']:.3f} -> {v['T6']['cv_final']:.3f}) |")
L += ["", "## Per-cycle hop factors (mean landmark distance, each evaluated snapshot / the one before; ideal 2 per cycle of 8x)", ""]
for name, e in geo.items():
    for key in ("from_level0", "from_level6", "primary"):
        if key in e:
            for g in ("vertex", "dual"):
                rows = e[key][g]["rows"]
                L.append(f"- {name} ({key}, {g}): " + ", ".join(f"{r['label']} d={r['mean_dist']:.1f}" + (f" (x{r['cycle_factor']:.3f})" if r["cycle_factor"] else "") for r in rows)
                         + f"; T1 from this baseline: {pf(e[key][g]['T1']['pass'])} ({e[key][g]['T1']['final_ratio']:.2f} vs {e[key][g]['T1']['final_ideal']:.2f})")
            break
L += ["", "## Hop spheres and wave fronts", "", "| mesh | graph | hop sphere max/min, whitened (H1 <= 1.10) | wave A_raw | wave A_white (W1 <= 1.02) | sigma/a | read at R/a | speed (box/tick) |", "|---|---|---|---|---|---|---|---|"]


def frow(lab, g, e):
    w = e.get("wave", {}); h = e.get("hop")
    if "A_raw" not in w:
        return f"| {lab} | {g} | {h['white_max_over_min'] if h else ''} | not done | | | | |"
    return (f"| {lab} | {g} | {(str(round(h['white_max_over_min'], 3)) + ' ' + pf(h['white_max_over_min'] <= 1.10)) if h else '-'} | {w['A_raw']:.4f} | {w['A_white']:.4f} {pf(w['A_white'] <= 1.02)} | {w['sigma_over_a']:.2f} | "
            f"{w['radius_over_a']:.1f} | {w.get('speed_box_per_tick', float('nan')):.5f} |")


for k, e in fr["kuhn"].items():
    L.append(frow("Rule 1 Kuhn " + k.split("_")[0], k.split("_")[1], e))
for k, e in fr["trend_L18"].items():
    L.append(frow("Rule 1 Kuhn L18, " + k.split("_")[1], k.split("_")[0], {"wave": e}))
for w, e in fr.get("rule2_kuhn", {}).items():
    L.append(frow("Rule 2 Kuhn, 5 red levels", w, e))
if "control_cubic" in fr:
    c = fr["control_cubic"]
    L.append(frow("Control: cubic lattice", "vg", {"hop": c["hop"], "wave": c["wave_sigma4"]})); L.append(frow("Control: cubic, sigma 2", "vg", {"wave": c["wave_sigma2"]}))
    L.append(frow("Control: cubic, point source", "vg", {"wave": c["wave_point_source"]}))
for k, e in po.items():
    for n, w in enumerate(e["wave_4a"]):
        L.append(frow(f"Rule 1 Poisson {k.split('_')[0]}, source {n+1}", k.split("_")[1], {"wave": w}))
    for w in e.get("wave_8a", []):
        L.append(frow(f"Rule 1 Poisson {k.split('_')[0]}, sigma 8a (read at 6 sigma)", k.split("_")[1], {"wave": w}))
L += ["", "W3 (consecutive levels, Kuhn): " + "; ".join(f"{k}: shear {v['shear']:.4f}, speed step {v['speed_step']:.4f}" for k, v in w3.items())]
L += ["", "## Clocks (staggered runs)", "", "| variant | forced share | forced before own time | closure depth | gen spread | log2 N ripple | largest 1-tick N ratio | ticks holding 90% of splits | region cv (mid-period 6.5, 9.5, 12.5) | cross-generation faces (same) |", "|---|---|---|---|---|---|---|---|---|---|"]
for n, e in clock.items():
    s = e["series_last_period"] or {}
    mp = e["mid_period"]
    L.append(f"| {e['label']} | {e['forced_share']:.2f} | {e['forced_before_own_time_share']:.2f} | {e['max_closure_depth']} | {s.get('max_generation_spread_all_run', 'n/a')} | {s.get('log2N_ripple_peak_to_peak', float('nan')):.3f} | "
             f"{s.get('largest_one_tick_ratio', float('nan')):.3f} | {s.get('share_of_ticks_holding_90pct_of_splits', float('nan')):.2f} | {', '.join(f'{v['region_count_cv']:.3f}' for v in mp.values())} | {', '.join(f'{v['cross_generation_face_share']:.3f}' for v in mp.values())} |")
if "post_hoc_large_start" in R:
    ph = R["post_hoc_large_start"]
    L += ["", "## Post hoc: 20000-point random start, level 3", ""]
    for lev, e in ph["levels"].items():
        for g, v in e.items():
            L.append(f"- level {lev}, {g}: d_H {v['d_H']:.2f}; slope by share of all cells inside the ball: " + ", ".join(f"{x['ball_share']:g}: {x['slope']:.2f}" for x in v["slopes"]))
    for w, runs in ph["wave_level3"].items():
        L.append(f"- wave fronts ({w}), A_raw at 4, 6, 8 sigma (radius in point spacings): " + "; ".join(", ".join(f"{r['A_raw']:.2f} ({r['radius_in_point_spacings']:.1f}; rms {r['rms_raw']:.3f})" for r in run) for run in runs))
open(f"{OUT}/tables.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
print("\nnot done:", json.dumps(R["not_done"]))
