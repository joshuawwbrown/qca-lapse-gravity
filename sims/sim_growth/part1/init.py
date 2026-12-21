"""Start state for Part 1: Poisson points on the unit 3-torus, their periodic Delaunay triangulation and
their kNN graph, 34 landmark tetrads and 200 bookkeeping regions.  Coordinates are used here only; the
Pachner and edge-split rules never see them.  Usage: python3 init.py <outdir>
"""
import sys
import numpy as np
from common import periodic_delaunay, knn_edges, tet_edges, write_graph, write_landmarks
from scipy.spatial import cKDTree

N0, K, NTET, NREG, SEED = 20000, 10, 34, 200, 1
out = sys.argv[1]
rng = np.random.default_rng(SEED)
P = rng.random((N0, 3))
np.save(f"{out}/points0.npy", P)

tets = periodic_delaunay(P)
with open(f"{out}/start_tets.bin", "wb") as f:
    np.array([N0, len(tets)], dtype=np.int32).tofile(f)
    tets.tofile(f)
a, b = tet_edges(tets, N0)
write_graph(f"{out}/start_delaunay.vg", N0, a, b)
ka, kb = knn_edges(P, K)
write_graph(f"{out}/start_knn.vg", N0, ka, kb)


def pdist(x, y):
    d = np.abs(x - y)
    d = np.minimum(d, 1 - d)
    return np.sqrt((d * d).sum(-1))


# landmark tetrads: 4 start cells, all six separations at least 0.33 of the box side (about 9 cell spacings)
tetrads = []
while len(tetrads) < NTET:
    c = rng.choice(N0, 4, replace=False)
    if all(pdist(P[c[i]], P[c[j]]) >= 0.33 for i in range(4) for j in range(i + 1, 4)):
        tetrads.append(c)
tetrads = np.array(tetrads)
write_landmarks(f"{out}/start.lm", tetrads)
np.save(f"{out}/landmark_pos.npy", P[tetrads.ravel()])

# 200 bookkeeping regions (nearest of 200 seed cells), about 100 cells each, to follow lineage counts
seeds = P[rng.choice(N0, NREG, replace=False)]
region = cKDTree(seeds, boxsize=1.0).query(P)[1].astype(np.int32)
with open(f"{out}/start_regions.bin", "wb") as f:
    np.array([NREG], dtype=np.int32).tofile(f)
    region.tofile(f)
print(f"N0 {N0}: Delaunay {len(tets)} tets, mean degree {2*len(a)/N0:.3f}; kNN k={K} mean degree {2*len(ka)/N0:.3f}; "
      f"{NTET} tetrads; regions {NREG} (cells per region {np.bincount(region).mean():.0f} +- {np.bincount(region).std():.0f})")
