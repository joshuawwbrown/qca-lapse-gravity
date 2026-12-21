"""Control (b): fresh Poisson points at the same density as a grown network (no growth history).
Writes the kNN graph and the Delaunay cell graph with landmarks at the same positions as the start.
Usage: python3 fresh.py <outdir> <N> [knn|delaunay|both]
"""
import sys, time
import numpy as np
from common import periodic_delaunay, knn_edges, tet_edges, write_graph, write_landmarks, nearest_ids

out, N = sys.argv[1], int(sys.argv[2])
what = sys.argv[3] if len(sys.argv) > 3 else "both"
rng = np.random.default_rng(101 + N)
P = rng.random((N, 3))
lm = nearest_ids(P, np.load(f"{out}/landmark_pos.npy"))
if what in ("knn", "both"):
    t = time.time(); a, b = knn_edges(P, 10)
    write_graph(f"{out}/fresh_knn_{N}.vg", N, a, b); write_landmarks(f"{out}/fresh_knn_{N}.lm", lm)
    print(f"fresh kNN N={N}: mean degree {2*len(a)/N:.3f} ({time.time()-t:.0f}s)", flush=True)
if what in ("delaunay", "both"):
    t = time.time(); tets = periodic_delaunay(P); a, b = tet_edges(tets, N)
    write_graph(f"{out}/fresh_delaunay_{N}.vg", N, a, b); write_landmarks(f"{out}/fresh_delaunay_{N}.lm", lm)
    print(f"fresh Delaunay N={N}: {len(tets)} tets, mean degree {2*len(a)/N:.3f} ({time.time()-t:.0f}s)", flush=True)
