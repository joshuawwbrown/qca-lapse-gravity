"""Build the start meshes and landmark positions (the only place where coordinates feed anything).

Usage: python3 make_start.py <outdir>
  poisson.start       300 Poisson points (seed 1), periodic Delaunay, barycentric 1->24, phases 0
  poisson_ph.start    same mesh, phase uniform random per start tetrahedron (seed 21)
  kuhn3.start         Kuhn torus 3^3 cubes (162 tetrahedra), phases 0
  kuhn6_ph.start      Kuhn torus 6^3 cubes (1296 tetrahedra), random phases (seed 21);  kuhn6.start: phases 0
  rawdel.start        3000 Poisson points (seed 2), raw periodic Delaunay, labels = global vertex order, type 0
  *.lmpos             landmark positions: 16 tetrads, separations >= 0.33 box (seed 5)
"""
import sys, json
import numpy as np
from meshlib import periodic_delaunay, barycentric, kuhn_torus, write_start, write_positions, pick_tetrads

out = sys.argv[1]
NTETRAD = 16
info = {}

# Poisson, pre-subdivided
P = np.random.default_rng(1).random((300, 3))
tets, U = periodic_delaunay(P)
X, pieces, par = barycentric(tets, U)
nt = len(pieces)
write_start(f"{out}/poisson.start", X, pieces, np.zeros(nt), np.zeros(nt), np.arange(nt), 1.0)
write_start(f"{out}/poisson_ph.start", X, pieces, np.zeros(nt), np.random.default_rng(21).random(nt), np.arange(nt), 1.0)
tet4 = pick_tetrads(X, 1.0, NTETRAD, np.random.default_rng(5))
write_positions(f"{out}/poisson.lmpos", X[tet4.ravel()])
# valence of the original edges (number of Delaunay tetrahedra round each): the wave-metric angle there is 90 n degrees
e = np.concatenate([np.sort(tets[:, [i, j]], axis=1) for i in range(4) for j in range(i + 1, 4)])
_, val = np.unique(e, axis=0, return_counts=True)
info["poisson"] = {"points": 300, "delaunay_tets": int(len(tets)), "start_tets": int(nt), "start_vertices": int(len(X)),
                   "original_edge_valence_hist": np.bincount(val).tolist(), "original_edge_valence_mean": float(val.mean())}

# Kuhn tori
for m, name, seed in ((3, "kuhn3", None), (6, "kuhn6", None), (6, "kuhn6_ph", 21)):
    Xk, Tk = kuhn_torus(m)
    ph = np.zeros(len(Tk)) if seed is None else np.random.default_rng(seed).random(len(Tk))
    write_start(f"{out}/{name}.start", Xk, Tk, np.zeros(len(Tk)), ph, np.arange(len(Tk)), float(m))
    # landmark positions on the quarter-cube corner lattice (vertices from level 6 on)
    rng = np.random.default_rng(5)
    Q = rng.integers(0, 4 * m, size=(4000, 3)) / 4.0
    Q = np.unique(Q, axis=0); Q = Q[rng.permutation(len(Q))]
    write_positions(f"{out}/{name}.lmpos", Q[pick_tetrads(Q, float(m), NTETRAD, rng).ravel()])
    info[name] = {"cubes": m ** 3, "start_tets": int(len(Tk))}

# raw Delaunay ablation: tagged by the global vertex order, type 0
P2 = np.random.default_rng(2).random((3000, 3))
t2, _ = periodic_delaunay(P2)
t2 = np.sort(t2, axis=1)
write_start(f"{out}/rawdel.start", P2, t2, np.zeros(len(t2)), np.zeros(len(t2)), np.arange(len(t2)), 1.0)
write_positions(f"{out}/rawdel.lmpos", P2[pick_tetrads(P2, 1.0, NTETRAD, np.random.default_rng(5)).ravel()])
info["rawdel"] = {"points": 3000, "start_tets": int(len(t2))}

json.dump(info, open(f"{out}/start_info.json", "w"), indent=1)
print(json.dumps(info))
