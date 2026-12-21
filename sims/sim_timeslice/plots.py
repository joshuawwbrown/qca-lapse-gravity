"""Plots for Plan C from out/results.json and out/jobs/.  Usage: python3 plots.py   (after analyse.py)"""
import json, os
import numpy as np
import plotstyle
from plotstyle import plt, SERIES, INK2, AXIS
from frontlib import coarsen

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out"); PL = os.path.join(HERE, "plots")
plotstyle.apply()
R = json.load(open(f"{OUT}/results.json"))


def J(name):
    p = f"{OUT}/jobs/{name}.json"
    return json.load(open(p)) if os.path.exists(p) else None


# one fixed colour per run, everywhere
RUNS = [("rule1_kuhn", "Rule 1, Kuhn torus", "from_level6"), ("rule1_poisson", "Rule 1, Poisson start", "from_level0"), ("rule2_poisson", "Rule 2 (red), Poisson start", "primary"),
        ("abl_rawdel", "Ablation: raw Delaunay start", "primary"), ("abl_random", "Ablation: random edge", "primary"), ("abl_pachner", "Ablation: Pachner (Plan A)", "primary")]
COL = {r[0]: SERIES[i] for i, r in enumerate(RUNS)}
MARK = {"rule1_kuhn": "o", "rule1_poisson": "s", "rule2_poisson": "D", "abl_rawdel": "^", "abl_random": "v", "abl_pachner": "X"}

# ---- 1. hop distance against growth
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
for a, g in zip(ax, ("vertex", "dual")):
    xs = np.array([1, 4096]); a.plot(xs, xs ** (1 / 3), color=INK2, lw=1, ls="--", label="3D: (cells)^(1/3)")
    for name, lab, key in RUNS:
        e = R["geometry"].get(name)
        if not e or key not in e:
            continue
        rows = e[key][g]["rows"]; n0 = rows[0]["N"]
        a.plot([r["N"] / n0 for r in rows], [r["hop_ratio"] for r in rows], color=COL[name], marker=MARK[name], ms=6, label=lab)
    a.set_xscale("log", base=2); a.set_yscale("log", base=2); a.set_xlabel("cells / cells at first snapshot")
    a.set_title("Vertices as cells" if g == "vertex" else "Tetrahedra as cells")
ax[0].set_ylabel("landmark hop distance / first snapshot"); ax[1].legend(loc="upper left")
fig.suptitle("Hop distance between landmark cells against growth", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(); fig.savefig(f"{PL}/hop_growth.png"); plt.close(fig)

# ---- 2. dimension and largest degree
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax[0].axhspan(2.8, 3.2, color="#efefef", zorder=0); ax[0].text(2 ** 6.4, 2.82, "pass band 2.8-3.2", color=INK2, fontsize=8, va="bottom")
for name, lab, key in RUNS:
    e = R["geometry"].get(name)
    if not e or key not in e:
        continue
    rows = e[key]["vertex"]["rows"]; n0 = rows[0]["N"]; x = [r["N"] / n0 for r in rows]
    ax[0].plot(x, [r["d_H"] for r in rows], color=COL[name], marker=MARK[name], ms=6, label=lab)
    ax[1].plot(x, [r["deg_max"] for r in rows], color=COL[name], marker=MARK[name], ms=6, label=lab)
for a in ax:
    a.set_xscale("log", base=2); a.set_xlabel("cells / cells at first snapshot")
ax[0].set_ylabel("ball-growth dimension d_H (vertex graph)"); ax[0].set_title("Dimension"); ax[1].set_yscale("log"); ax[1].set_ylabel("largest number of links on one cell"); ax[1].set_title("Hubs")
ax[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout(); fig.savefig(f"{PL}/dimension_and_hubs.png", bbox_inches="tight"); plt.close(fig)

# ---- 3. radius against direction along one great circle: hop sphere and wave front
def slice_curve(rec, k=16, width_deg=7):
    r, d, w = coarsen(rec, k)
    p = np.array([1, -1, 0]) / np.sqrt(2); e1 = np.array([0, 0, 1.0]); e2 = np.array([1, 1, 0]) / np.sqrt(2)
    ok = (np.abs(d @ p) < np.sin(np.radians(width_deg))) & (w > 0)
    th = np.degrees(np.arctan2(d[ok] @ e2, d[ok] @ e1)) % 360; o = np.argsort(th)
    # average in 10-degree steps
    edges = np.arange(0, 361, 10); idx = np.digitize(th[o], edges) - 1; rr = r[ok][o]
    x = np.array([edges[i] + 5 for i in range(36) if (idx == i).any()]); y = np.array([rr[idx == i].mean() for i in range(36) if (idx == i).any()])
    return x, y / r[w > 0].mean()


def last_hop(h):
    return [s for s in h["shells"] if s["why"] == "largest inside lim"][-1]


def rec8(w):
    return [r for r in w["records"] if r["rec"] == 8][-1]


panels = []
for name, title in (("fronts_k3_6_vg", "Rule 1, Kuhn level 18, vertices as cells"), ("fronts_k3_6_dg", "Rule 1, Kuhn level 18, tetrahedra as cells")):
    j = J(name)
    if j:
        panels.append((title, [("hop sphere", last_hop(j["hop"]), SERIES[0]), ("wave front", rec8(j["wave"]), SERIES[1])]))
j = J("controls")
if j:
    panels.append(("Control: cubic lattice", [("hop sphere", last_hop(j["hop"]), SERIES[0]), ("wave front", rec8(j["wave_sigma4"]), SERIES[1])]))
j = J("fronts_p_3_dg")
if j:
    panels.append(("Rule 1, Poisson start level 9, tetrahedra as cells (start coordinates)", [("hop sphere", [s for s in j["hop"][0]["shells"] if s["mean_r"] >= 0.2][0], SERIES[0]), ("wave front", rec8(j["wave_4a"][0]), SERIES[1])]))
if panels:
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 6.6), sharex=True, sharey=True); ax = ax.ravel()
    for a, (title, curves) in zip(ax, panels):
        a.axhline(1, color=AXIS, lw=1)
        for lab, rec, c in curves:
            x, y = slice_curve(rec); a.plot(x, y, color=c, marker="o", ms=3.5, label=lab)
        a.set_title(title); a.set_xticks([0, 90, 180, 270, 360])
    for a in ax[len(panels):]:
        a.axis("off")
    ax[0].legend(loc="upper right"); ax[0].set_ylabel("radius / mean radius"); ax[2].set_ylabel("radius / mean radius")
    for a in ax[2:]:
        a.set_xlabel("direction along the great circle through [001] and [110] (degrees)")
    fig.suptitle("Hop sphere and wave front from the same source: round fronts inside one crystal, not on the random start", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(f"{PL}/front_shape_by_direction.png"); plt.close(fig)

# ---- 4. anisotropy summary: hop sphere and wave front, every mesh
rows = []
for k, e in R["fronts"]["kuhn"].items():
    L, w = k.split("_"); rows.append((f"Rule 1 Kuhn {L}, {'vertices' if w == 'vg' else 'tetrahedra'}", e["hop"]["white_max_over_min"], e["wave"].get("A_white")))
for w, e in R["fronts"].get("rule2_kuhn", {}).items():
    rows.append((f"Rule 2 Kuhn, {'vertices' if w == 'vg' else 'tetrahedra'}", e["hop"]["white_max_over_min"], e["wave"].get("A_white")))
c = R["fronts"].get("control_cubic")
if c:
    rows.append(("Control: cubic lattice", c["hop"]["white_max_over_min"], c["wave_sigma4"]["A_white"]))
for k, e in R["fronts"]["poisson"].items():
    if k.startswith("L9"):
        hb = e.get("hop_ball_0.3box") or [{}]
        rows.append((f"Rule 1 Poisson start L9, {'vertices' if k.endswith('vg') else 'tetrahedra'}, raw", hb[0].get("max_over_min_96bins"), e["wave_4a"][0].get("A_raw")))
if rows:
    fig, a = plt.subplots(figsize=(9.5, 0.36 * len(rows) + 1.6)); y = np.arange(len(rows))[::-1]
    a.axvline(0.10, color=SERIES[0], lw=1, ls="--"); a.axvline(0.02, color=SERIES[1], lw=1, ls="--")
    a.text(0.10, len(rows) - 0.4, " hop threshold 1.10", color=INK2, fontsize=8); a.text(0.02, len(rows) - 0.4, " wave threshold 1.02", color=INK2, fontsize=8, ha="right")
    a.scatter([r[1] - 1 if r[1] else np.nan for r in rows], y, color=SERIES[0], s=42, label="hop sphere", zorder=3, edgecolor="white", linewidth=1)
    a.scatter([r[2] - 1 if r[2] else np.nan for r in rows], y, color=SERIES[1], s=42, marker="D", label="wave front (sigma = 4 cells)", zorder=3, edgecolor="white", linewidth=1)
    a.set_yticks(y); a.set_yticklabels([r[0] for r in rows]); a.set_xscale("log"); a.set_xlabel("largest / smallest radius over directions, minus 1 (affine map removed, except 'raw')")
    a.set_ylim(-0.7, len(rows) + 0.2); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2); a.set_title("Isotropy: hop spheres fail 1.10 everywhere; wave fronts pass 1.02 inside one crystal")
    fig.tight_layout(); fig.savefig(f"{PL}/anisotropy_summary.png", bbox_inches="tight"); plt.close(fig)

# ---- 5. wave anisotropy against pulse width
fig, a = plt.subplots(figsize=(6.2, 4.2)); t = R["fronts"]["trend_L18"]; k18 = R["fronts"]["kuhn"]
for w, lab, col, mk in (("vg", "Rule 1 Kuhn L18, vertices", SERIES[0], "o"), ("dg", "Rule 1 Kuhn L18, tetrahedra", SERIES[1], "s")):
    pts = [(t.get(f"{w}_sigma2a") or {}), (k18.get(f"L18_{w}") or {}).get("wave", {}), (t.get(f"{w}_sigma8a") or {})]
    pts = [(p["sigma_over_a"], p["A_white"] - 1) for p in pts if "A_white" in p]
    if pts:
        a.plot(*zip(*pts), color=col, marker=mk, ms=6, label=lab)
if c:
    a.plot([c["wave_sigma2"]["sigma_over_a"], c["wave_sigma4"]["sigma_over_a"]], [c["wave_sigma2"]["A_white"] - 1, c["wave_sigma4"]["A_white"] - 1], color=SERIES[2], marker="D", ms=6, label="Control: cubic lattice")
a.axhline(0.02, color=INK2, lw=1, ls="--"); a.text(2.05, 0.021, "threshold 1.02", color=INK2, fontsize=8, va="bottom")
a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlabel("pulse half-width sigma (cells)"); a.set_ylabel("front radius max/min - 1 (read at 8 sigma)")
a.set_title("Longer waves are rounder"); a.legend(loc="lower left")
fig.tight_layout(); fig.savefig(f"{PL}/wave_anisotropy_vs_width.png"); plt.close(fig)

# ---- 6. clocks: births within one period
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
SPEC = [("sA", "A: inherited phase", 1.1), ("sB", "B: second child +0.618", 1.1), ("sB2", "B2: second child +0.1", 1.1), ("sC", "C: reset at birth", 1.1)]
S = lambda u, r: 60 * (r ** u - 1) / (r - 1)
for i, (n, lab, r) in enumerate(SPEC):
    p = f"{OUT}/series_{n}.txt"
    if not os.path.exists(p):
        continue
    d = np.loadtxt(p); t0, t1 = S(11, r), S(12, r); w = d[(d[:, 0] >= t0 - 1) & (d[:, 0] <= t1)]
    x = (w[:, 0] - t0) / (t1 - t0)
    ax[0].plot(x, w[:, 1] / (1296 * 2 ** 11), color=SERIES[i], label=lab); ax[1].plot(x, w[:, 2], color=SERIES[i], label=lab)
ax[0].plot([0, 1], [1, 2], color=INK2, lw=1, ls="--", label="even in time"); ax[0].set_yscale("log", base=2)
ax[0].set_xlabel("position in the period (generation 11 to 12)"); ax[0].set_ylabel("cells / cells in generation 11"); ax[0].set_title("Births over one period"); ax[0].legend(loc="lower right")
ax[1].set_xlabel("position in the period (generation 11 to 12)"); ax[1].set_ylabel("sd / mean of cell counts over 1296 lineages"); ax[1].set_title("Evenness in space over one period")
fig.suptitle("Clock variants: smooth in time or even in space, not both", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(); fig.savefig(f"{PL}/clock_variants.png"); plt.close(fig)
print("plots written:", sorted(os.listdir(PL)))
