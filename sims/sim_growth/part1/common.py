"""Shared helpers for Part 1: graph file format, periodic Delaunay, kNN graphs.

Graph file (little endian): int64 n, int64 m, int64 off[n+1], int32 adj[m]  (m = number of directed entries).
Landmark file: int32 count, int32 ids[count]  (count = 4 x number of tetrads).
"""
import numpy as np
from scipy.spatial import cKDTree, Delaunay


def write_graph(path, n, src, dst):
    """Write an undirected graph given each edge once (src[i], dst[i])."""
    s = np.concatenate([src, dst]).astype(np.int64)
    d = np.concatenate([dst, src]).astype(np.int32)
    order = np.argsort(s, kind="stable")
    s, d = s[order], d[order]
    off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(s, minlength=n), out=off[1:])
    with open(path, "wb") as f:
        np.array([n, len(d)], dtype=np.int64).tofile(f)
        off.tofile(f)
        d.tofile(f)


def write_landmarks(path, ids):
    ids = np.asarray(ids, dtype=np.int32).ravel()
    with open(path, "wb") as f:
        np.array([len(ids)], dtype=np.int32).tofile(f)
        ids.tofile(f)


def knn_edges(P, k):
    """Symmetrised k-nearest-neighbour graph on the unit 3-torus; returns unique edges (i < j)."""
    n = len(P)
    idx = cKDTree(P, boxsize=1.0).query(P, k=k + 1, workers=2)[1][:, 1:]
    a = np.repeat(np.arange(n, dtype=np.int64), k)
    b = idx.ravel().astype(np.int64)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = np.unique(lo * n + hi)
    return key // n, key % n


def periodic_delaunay(P, pad_spacings=6.0):
    """Delaunay triangulation of points on the unit 3-torus. Returns tets as original point indices.

    Points are replicated in a shell of width pad around the box; one representative per periodic
    tetrahedron is kept (centroid inside the box). The result is checked: every face must occur twice.
    """
    n = len(P)
    pad = min(0.5, pad_spacings * n ** (-1.0 / 3.0))
    pts, ids = [P], [np.arange(n)]
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            for sz in (-1, 0, 1):
                if sx == sy == sz == 0:
                    continue
                Q = P + np.array([sx, sy, sz])
                m = np.all((Q > -pad) & (Q < 1 + pad), axis=1)
                pts.append(Q[m])
                ids.append(np.nonzero(m)[0])
    A = np.vstack(pts)
    ids = np.concatenate(ids)
    tri = Delaunay(A).simplices
    c = A[tri].mean(axis=1)
    keep = np.all((c >= 0) & (c < 1), axis=1)
    tets = ids[tri[keep]].astype(np.int64)
    # manifold check: each face (sorted vertex triple) appears exactly twice
    f = np.concatenate([np.sort(tets[:, [1, 2, 3]], axis=1), np.sort(tets[:, [0, 2, 3]], axis=1),
                        np.sort(tets[:, [0, 1, 3]], axis=1), np.sort(tets[:, [0, 1, 2]], axis=1)])
    key = (f[:, 0].astype(np.uint64) * np.uint64(n) + f[:, 1].astype(np.uint64)) * np.uint64(n) + f[:, 2].astype(np.uint64)
    _, cnt = np.unique(key, return_counts=True)
    if not np.all(cnt == 2):
        raise RuntimeError(f"periodic Delaunay failed the face check: {np.bincount(cnt)}")
    return tets.astype(np.int32)


def tet_edges(tets, n):
    t = tets.astype(np.int64)
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    lo = np.concatenate([np.minimum(t[:, i], t[:, j]) for i, j in pairs])
    hi = np.concatenate([np.maximum(t[:, i], t[:, j]) for i, j in pairs])
    key = np.unique(lo * n + hi)
    return key // n, key % n


def nearest_ids(P, X):
    """Index of the point of P nearest to each position in X (periodic)."""
    return cKDTree(P, boxsize=1.0).query(X)[1]
