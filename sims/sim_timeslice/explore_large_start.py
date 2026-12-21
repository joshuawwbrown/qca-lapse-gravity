"""POST HOC follow-up (see the last amendment in thresholds.json): a larger random start, to see how the mesh built
by rule 1 looks at scales of many start cells.  Usage: python3 explore_large_start.py"""
import json, os, time
import numpy as np
from meshlib import periodic_delaunay, barycentric, write_start, write_positions, pick_tetrads
from run_all import grow, measure_pair, fronts, spacing, OUT, SNAP, JOBS
from estimators import d_hausdorff

t0 = time.time(); NP = 20000
P = np.random.default_rng(3).random((NP, 3))
tets, U = periodic_delaunay(P); X, pieces, par = barycentric(tets, U); nt = len(pieces)
write_start(f"{OUT}/big.start", X, pieces, np.zeros(nt), np.zeros(nt), np.arange(nt), 1.0)
write_positions(f"{OUT}/big.lmpos", X[pick_tetrads(X, 1.0, 16, np.random.default_rng(5)).ravel()])
e = np.concatenate([np.sort(tets[:, [i, j]], axis=1) for i in range(4) for j in range(i + 1, 4)]); _, val = np.unique(e, axis=0, return_counts=True)
snaps, err = grow("big", "big", "snaps=0,3", f"lm={OUT}/big.lmpos", "coords=1")
out = {"points": NP, "delaunay_tets": int(len(tets)), "start_tets": int(nt), "edge_valence_mean": float(val.mean()), "snaps": snaps, "levels": {}}


def slopes(m):
    V = np.array(m["ball_mean"]); N = m["N"]; res = []
    for frac in (1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.25):
        idx = np.where(V <= frac * N)[0]
        if len(idx) and idx[-1] >= 4:
            r = int(idx[-1]); r1 = int(np.ceil(r / 2)); res.append({"ball_share": frac, "r": r, "slope": float(np.log(V[r] / V[r1]) / np.log(r / r1)), "ball_cv": float(m["ball_cv"][r])})
    return res


for i, L in ((0, 0), (1, 3)):
    m = measure_pair("big", i)
    out["levels"][str(L)] = {g: {"N": m[g]["N"], "d_H": d_hausdorff(m[g])[0], "slopes": slopes(m[g]), "ecc": m[g]["ecc_mean"], "mean_dist": float(np.mean(m[g]["tetrad_dist"])), "deg_max": m[g]["deg_max"]} for g in ("vertex", "dual")}
a = spacing(1.0, snaps[1]["tets"]); out["a"] = a; out["point_spacing_over_a"] = NP ** (-1 / 3) / a; out["wave"] = {}
for w, ext in (("dg", "tx"), ("vg", "vx")):
    out["wave"][w] = [fronts(f"{SNAP}/big_1.{w}", f"{SNAP}/big_1.{ext}", 1.0, c, "mode=wave", f"sigma={4 * a}", "rec=4,6,8") for c in ((0.5, 0.5, 0.5), (0.2, 0.7, 0.4), (0.8, 0.3, 0.9))]
out["wall_s"] = time.time() - t0
json.dump(out, open(f"{JOBS}/explore_big.json", "w"))
open(f"{OUT}/timing.log", "a").write(f"explore_big {out['wall_s']:.1f}\n")
print("done", out["wall_s"])
