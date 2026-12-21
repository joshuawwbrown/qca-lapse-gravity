"""Small-scale scan (to 8 N0 = 160000 cells) of Pachner-rule variants, used to pick which variants get a
full-size run.  Not part of the pass/fail table.  Output: out/part1/explore_variants.json
"""
import json, os, subprocess, sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "out"); TMP = os.path.join(OUT, "snap")
VARIANTS = {
    "insert greedy (main rule)":            ["birth=insert", "relax=1"],
    "insert greedy + degree term 1":        ["birth=insert", "relax=1", "alpha=1"],
    "bisect, no flips":                     ["birth=bisect", "relax=0"],
    "bisect greedy":                        ["birth=bisect", "relax=1"],
    "bisect greedy + degree term 1":        ["birth=bisect", "relax=1", "alpha=1"],
    "bisect greedy + degree term 4":        ["birth=bisect", "relax=1", "alpha=4"],
    "insert thermal R=20 beta=2":           ["birth=insert", "thermal=20", "beta=2"],
    "insert thermal R=20 beta=0.5":         ["birth=insert", "thermal=20", "beta=0.5"],
    "bisect thermal R=20 beta=2":           ["birth=bisect", "thermal=20", "beta=2"],
    "bisect thermal R=20 beta=2 + deg 1":   ["birth=bisect", "thermal=20", "beta=2", "alpha=1"],
    "bisect thermal R=100 beta=1 + deg 1":  ["birth=bisect", "thermal=100", "beta=1", "alpha=1"],
    "insert thermal R=100 beta=1 + deg 1":  ["birth=insert", "thermal=100", "beta=1", "alpha=1"],
}
def one(item):
    i, (name, args) = item; p = f"{TMP}/ex{i}"
    g = subprocess.run(["./pachner", f"{OUT}/start_tets.bin", f"{OUT}/start_regions.bin", f"{OUT}/start.lm", p, "nfinal=160000", "seed=11"] + args, cwd=HERE, check=True, capture_output=True, text=True)
    gen = [json.loads(l) for l in g.stdout.strip().split("\n")]
    res = {"name": name, "args": args}
    for j in (0, 3):
        m = json.loads(subprocess.run(["./measure", f"{p}_{j}.vg", f"{p}_{j}.lm", "spectral=0", "edges=0", "balls=24"], cwd=HERE, check=True, capture_output=True, text=True).stdout)
        V = np.array(m["ball_mean"]); rmax = np.where(V <= 0.25 * m["N"])[0][-1]; r1 = int(np.ceil(rmax / 2))
        res[j] = {"d": m["tetrad_dist"], "deg_sd": m["deg_sd"], "deg_max": m["deg_max"], "deg_mean": m["deg_mean"], "dH": float(np.log(V[rmax] / V[r1]) / np.log(rmax / r1)),
                  "ecc": m["ecc_mean"], "val_mean": gen[j]["val_mean"], "val_sd": gen[j]["val_sd"], "val_max": gen[j]["val_max"], "secs": gen[j]["secs"]}
    for j in range(4):
        for ext in ("vg", "dg", "lm", "dlm"):
            if os.path.exists(f"{p}_{j}.{ext}"): os.remove(f"{p}_{j}.{ext}")
    r = (np.array(res[3]["d"], float) / np.array(res[0]["d"], float)).mean(); res["hop_ratio"] = float(r)
    print(f"{name:38s} hop ratio at 8 N0: {r:.3f} (ideal 2.000, static Delaunay control 1.900) | degree mean {res[3]['deg_mean']:.2f} sd {res[3]['deg_sd']:.2f} max {res[3]['deg_max']} | "
          f"valence mean {res[3]['val_mean']:.2f} sd {res[3]['val_sd']:.2f} max {res[3]['val_max']} | d_H {res[3]['dH']:.2f} | ecc {res[3]['ecc']:.1f} | {res[3]['secs']:.0f}s", flush=True)
    return res
if __name__ == "__main__":
    os.makedirs(TMP, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as ex: out = list(ex.map(one, enumerate(VARIANTS.items())))
    json.dump(out, open(f"{OUT}/part1/explore_variants.json", "w"))
