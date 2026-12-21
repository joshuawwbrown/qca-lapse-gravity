"""Control (a), calibration only: growth on a coordinate scaffold.  Points live in the unit 3-torus; a child is
placed uniformly in its parent's k-nearest-neighbour ball; the cell graph is the symmetrised kNN graph.
This is 3D and expands by construction (see the critique); it calibrates the estimators.

Usage: python3 knn_scaffold.py <outdir> <outprefix> mode=poisson|gen|bd nfinal=1280000 seed=13
  poisson: each step every cell has a child with probability 0.05
  gen    : every cell has exactly one child per step
  bd     : each step every cell dies with probability 0.10, survivors have a child with probability 0.15
Writes <outprefix>_<j>.vg/.lm at each doubling and one JSON line per snapshot on stdout.
"""
import sys, json, time
import numpy as np
from scipy.spatial import cKDTree
from common import knn_edges, write_graph, write_landmarks

K = 10
out, prefix = sys.argv[1], sys.argv[2]
opt = dict(a.split("=") for a in sys.argv[3:])
mode, nfinal, seed = opt.get("mode", "poisson"), int(opt.get("nfinal", 1280000)), int(opt.get("seed", 13))
lam, mu = {"poisson": (0.05, 0.0), "gen": (1.0, 0.0), "bd": (0.15, 0.10)}[mode]
rng = np.random.default_rng(seed)
P = np.load(f"{out}/points0.npy")
N0 = len(P)
LM = np.load(f"{out}/landmark_pos.npy")
with open(f"{out}/start_regions.bin", "rb") as f:
    nreg = int(np.fromfile(f, dtype=np.int32, count=1)[0]); reg = np.fromfile(f, dtype=np.int32)
reg0 = np.bincount(reg, minlength=nreg).astype(float)
t0 = time.time()


def snapshot(j):
    n = len(P)
    tree = cKDTree(P, boxsize=1.0)
    a, b = knn_edges(P, K)
    write_graph(f"{prefix}_{j}.vg", n, a, b)
    write_landmarks(f"{prefix}_{j}.lm", tree.query(LM)[1])
    g = 8
    cnt = np.bincount(np.floor(P * g).astype(int) @ np.array([g * g, g, 1]), minlength=g ** 3)
    excess = cnt.var() / cnt.mean() ** 2 - 1 / cnt.mean()          # non-Poisson relative count variance in 1/512 boxes
    nn = tree.query(P, k=2, workers=2)[0][:, 1].mean() / (0.554 * n ** (-1 / 3))
    gr = np.bincount(reg, minlength=nreg) / reg0
    print(json.dumps({"j": j, "N": n, "excess_count_var": float(excess), "excess_count_rms": float(np.sqrt(max(excess, 0))),
                      "nn_over_poisson": float(nn), "region_growth_mean": float(gr.mean()), "region_growth_cv": float(gr.std() / gr.mean()),
                      "region_inv_n0": float((1 / reg0).mean()), "secs": round(time.time() - t0, 1)}), flush=True)


snapshot(0)
j, target = 0, 2 * N0
while len(P) < nfinal:
    if mu > 0:
        keep = rng.random(len(P)) > mu
        P, reg = P[keep], reg[keep]
    par = np.nonzero(rng.random(len(P)) < lam)[0] if lam < 1 else np.arange(len(P))
    dk = cKDTree(P, boxsize=1.0).query(P[par], k=K + 1, workers=2)[0][:, K]
    u = rng.normal(size=(len(par), 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    child = (P[par] + dk[:, None] * u * rng.random((len(par), 1)) ** (1 / 3)) % 1.0
    P = np.vstack([P, child]); reg = np.concatenate([reg, reg[par]])
    if len(P) >= target:
        j += 1; snapshot(j); target *= 2
