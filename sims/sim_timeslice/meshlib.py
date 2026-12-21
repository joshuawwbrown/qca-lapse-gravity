"""Shared helpers: start meshes, file formats, and a small independent (numpy) bisection used as a cross-check
of grow.c and for the "no closure" ablation.

Start mesh file (read by grow.c): int32 nv, nt; float64 box; float32 xyz[nv][3]; int32 tet[nt][4] (ordered
x0..x3); uint8 type[nt]; float32 phase[nt]; int32 region[nt].
Graph file (read by measure and fronts): int64 n, int64 m, int64 off[n+1], int32 adj[m].
Coordinates are used to build the start mesh and to look at results; no growth rule reads them.
"""
import itertools
import numpy as np
from scipy.spatial import Delaunay


def write_start(path, X, tets, types, phase, region, box):
    with open(path, "wb") as f:
        np.array([len(X), len(tets)], dtype=np.int32).tofile(f)
        np.array([box], dtype=np.float64).tofile(f)
        np.asarray(X, dtype=np.float32).tofile(f)
        np.asarray(tets, dtype=np.int32).tofile(f)
        np.asarray(types, dtype=np.uint8).tofile(f)
        np.asarray(phase, dtype=np.float32).tofile(f)
        np.asarray(region, dtype=np.int32).tofile(f)


def read_start(path):
    with open(path, "rb") as f:
        nv, nt = np.fromfile(f, np.int32, 2)
        box = float(np.fromfile(f, np.float64, 1)[0])
        X = np.fromfile(f, np.float32, 3 * nv).reshape(nv, 3)
        tets = np.fromfile(f, np.int32, 4 * nt).reshape(nt, 4)
        types = np.fromfile(f, np.uint8, nt)
        phase = np.fromfile(f, np.float32, nt)
        region = np.fromfile(f, np.int32, nt)
    return X, tets, types, phase, region, box


def write_graph(path, n, src, dst):
    """Undirected graph given each edge once."""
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


def read_graph(path):
    with open(path, "rb") as f:
        n, m = np.fromfile(f, np.int64, 2)
        off = np.fromfile(f, np.int64, n + 1)
        adj = np.fromfile(f, np.int32, m)
    return int(n), off, adj


def write_ids(path, ids):
    ids = np.asarray(ids, dtype=np.int32).ravel()
    with open(path, "wb") as f:
        np.array([len(ids)], dtype=np.int32).tofile(f)
        ids.tofile(f)


def write_positions(path, P):
    P = np.asarray(P, dtype=np.float32).reshape(-1, 3)
    with open(path, "wb") as f:
        np.array([len(P)], dtype=np.int32).tofile(f)
        P.tofile(f)


def mi(d, box):
    return d - box * np.round(d / box)


# ---------------------------------------------------------------- start meshes
def periodic_delaunay(P):
    """Delaunay triangulation of points on the unit 3-torus.  Returns (tets as point ids, unwrapped corner
    coordinates [nt,4,3]).  One copy of each periodic tetrahedron is kept (centroid in the box); checked: every
    face (as a set of point ids) occurs exactly twice, and no tetrahedron spans half the box."""
    n = len(P)
    pts, ids = [], []
    for s in itertools.product((-1, 0, 1), repeat=3):
        pts.append(P + np.array(s)); ids.append(np.arange(n))
    A = np.vstack(pts); ids = np.concatenate(ids)
    m = np.all((A > -0.5) & (A < 1.5), axis=1)
    A, ids = A[m], ids[m]
    tri = Delaunay(A).simplices
    c = A[tri].mean(axis=1)
    keep = np.all((c >= 0) & (c < 1), axis=1)
    tets = ids[tri[keep]].astype(np.int64)
    U = A[tri[keep]]
    ext = (U.max(axis=1) - U.min(axis=1)).max()
    if ext >= 0.5:
        raise RuntimeError(f"a tetrahedron spans {ext:.2f} of the box; use more points")
    if len(np.unique(np.sort(tets, axis=1), axis=0)) != len(tets) or np.any(np.sort(tets, axis=1)[:, :-1] == np.sort(tets, axis=1)[:, 1:]):
        raise RuntimeError("periodic Delaunay: repeated tetrahedron or repeated vertex in a tetrahedron")
    f = np.concatenate([np.sort(tets[:, [j for j in range(4) if j != i]], axis=1) for i in range(4)])
    _, cnt = np.unique(f, axis=0, return_counts=True)
    if not np.all(cnt == 2):
        raise RuntimeError(f"periodic Delaunay failed the face check: {np.bincount(cnt)}")
    return tets, U


def barycentric(tets, U):
    """1 -> 24 barycentric subdivision.  Each piece is the ordered chain (vertex, edge midpoint, face centre,
    tetrahedron centre): the label order of plan item 2.  Returns (X, pieces[24 nt,4], parent tet of each piece)."""
    nt = len(tets)
    key2id, coords = {}, []

    def vid(key, xyz):
        i = key2id.get(key)
        if i is None:
            i = len(coords); key2id[key] = i; coords.append(xyz % 1.0)
        return i

    out = np.empty((24 * nt, 4), dtype=np.int64); par = np.repeat(np.arange(nt), 24); k = 0
    perms = list(itertools.permutations(range(4)))
    for t in range(nt):
        ids, xyz = tets[t], U[t]
        for p in perms:
            chain = []
            for j in range(4):
                sub = sorted(p[: j + 1])
                chain.append(vid(tuple(sorted(int(ids[q]) for q in sub)), xyz[sub].mean(axis=0)))
            out[k] = chain; k += 1
    return np.array(coords), out, par


def kuhn_torus(m):
    """m^3 cubes, each cut into 6 Kuhn tetrahedra (chains x, x+e_a, x+e_a+e_b, x+(1,1,1)); periodic; box side m."""
    def v(x, y, z):
        return ((x % m) * m + (y % m)) * m + (z % m)
    T = []
    for x in range(m):
        for y in range(m):
            for z in range(m):
                for p in itertools.permutations(range(3)):
                    c = [x, y, z]; ch = [v(*c)]
                    for a in p:
                        c[a] += 1; ch.append(v(*c))
                    T.append(ch)
    X = np.array([[x, y, z] for x in range(m) for y in range(m) for z in range(m)], dtype=float)
    return X, np.array(T, dtype=np.int64)


def pick_tetrads(P, box, ntet, rng, minsep=0.33):
    """ntet groups of 4 rows of P with all six separations >= minsep * box (periodic)."""
    out = []
    while len(out) < ntet:
        c = rng.choice(len(P), 4, replace=False)
        if all(np.linalg.norm(mi(P[c[i]] - P[c[j]], box)) >= minsep * box for i in range(4) for j in range(i + 1, 4)):
            out.append(c)
    return np.array(out)


# ---------------------------------------------------------------- independent numpy bisection (no closure)
EP = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def edge_keys(tets, big):
    t = tets.astype(np.int64)
    return np.stack([np.minimum(t[:, i], t[:, j]) * big + np.maximum(t[:, i], t[:, j]) for i, j in EP], axis=1)


BIG = np.int64(1) << 31


def bisect_level(tets, types, nv, X=None, box=None, mids=None):
    """One uniform level of newest-vertex bisection, every tetrahedron cutting its OWN refinement edge (x0,x3),
    no closure.  A midpoint belongs to its edge (the vertex pair) for good: `mids` = (sorted edge keys, vertex ids)
    of every edge cut so far, carried from level to level, so a tetrahedron that cuts an edge later than its
    neighbour reuses the neighbour's vertex.  Returns (tets, types, nv, hanging, X, mids): hanging = number of
    (tetrahedron, edge) incidences in the new mesh whose edge already has a midpoint (0 = conforming on edges)."""
    t = tets.astype(np.int64)
    lo, hi = np.minimum(t[:, 0], t[:, 3]), np.maximum(t[:, 0], t[:, 3])
    key = lo * BIG + hi
    mk, mv = mids if mids is not None else (np.empty(0, np.int64), np.empty(0, np.int64))
    pos = np.searchsorted(mk, key); pos_c = np.minimum(pos, max(len(mk) - 1, 0))
    known = (mk[pos_c] == key) if len(mk) else np.zeros(len(key), bool)
    newkeys, first, inv = np.unique(key[~known], return_index=True, return_inverse=True)
    z = np.empty(len(key), np.int64); z[known] = mv[pos_c[known]]; z[~known] = nv + inv
    x0, x1, x2, x3 = t.T
    g = types
    A = np.stack([x0, z, x1, x2], axis=1)
    B = np.where((g == 0)[:, None], np.stack([x3, z, x2, x1], axis=1), np.stack([x3, z, x1, x2], axis=1))
    new = np.concatenate([A, B]); nt = np.concatenate([(g + 1) % 3, (g + 1) % 3]).astype(np.uint8)
    if X is not None and len(newkeys):
        a, b = (lo[~known])[first], (hi[~known])[first]
        X = np.vstack([X, (X[a] + 0.5 * mi(X[b] - X[a], box)) % box])
    allk = np.concatenate([mk, newkeys]); allv = np.concatenate([mv, nv + np.arange(len(newkeys), dtype=np.int64)]); o = np.argsort(allk)
    mids = (allk[o], allv[o])
    hanging = int(np.isin(edge_keys(new, BIG).ravel(), mids[0]).sum())
    return new, nt, nv + len(newkeys), hanging, X, mids


def vertex_graph_edges(tets, nv):
    big = np.int64(nv + 1)
    k = np.unique(edge_keys(tets, big).ravel())
    return k // big, k % big


# ---------------------------------------------------------------- rule 2: red refinement (Bey), numpy
def red_level(tets, nv, X=None, box=None):
    """One uniform red refinement, 1 -> 8, Bey's rule: the inner octahedron is cut along x02-x13 and the children
    keep Bey's vertex order, so the choice of diagonal comes from the labels, never from coordinates."""
    big = np.int64(nv + 1)
    t = tets.astype(np.int64)
    ek = edge_keys(t, big)                                   # columns: 01 02 03 12 13 23
    keys, first, inv = np.unique(ek.ravel(), return_index=True, return_inverse=True)
    mid = (nv + inv).reshape(ek.shape)
    x0, x1, x2, x3 = t.T
    x01, x02, x03, x12, x13, x23 = mid.T
    kids = [(x0, x01, x02, x03), (x01, x1, x12, x13), (x02, x12, x2, x23), (x03, x13, x23, x3),
            (x01, x02, x03, x13), (x01, x02, x12, x13), (x02, x03, x13, x23), (x02, x12, x13, x23)]
    new = np.concatenate([np.stack(k, axis=1) for k in kids])
    if X is not None:
        a, b = keys // big, keys % big
        X = np.vstack([X, (X[a] + 0.5 * mi(X[b] - X[a], box)) % box])
    return new, nv + len(keys), X


def dual_graph_edges(tets):
    """Pairs of tetrahedra sharing a face; raises unless every face occurs exactly twice (conforming, closed)."""
    t = np.sort(tets.astype(np.int64), axis=1)
    nt = len(t)
    f = np.concatenate([t[:, [j for j in range(4) if j != i]] for i in range(4)])
    owner = np.tile(np.arange(nt), 4)
    order = np.lexsort((f[:, 2], f[:, 1], f[:, 0]))
    f, owner = f[order], owner[order]
    if not (np.all(f[0::2] == f[1::2]) and (len(f) < 4 or not np.any(np.all(f[1:-1:2] == f[2::2], axis=1)))):
        raise RuntimeError("faces do not pair up: mesh is not conforming")
    return owner[0::2], owner[1::2]


def centroids(X, tets, box):
    return (X[tets[:, 0]] + 0.25 * sum(mi(X[tets[:, k]] - X[tets[:, 0]], box) for k in (1, 2, 3))) % box
