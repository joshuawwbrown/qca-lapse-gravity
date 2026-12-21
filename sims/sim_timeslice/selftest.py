"""Code checks, all small.  Run before the production runs; prints PASS/FAIL lines and writes out/selftest.log.

 1. grow.c (dynamic engine with closure, uniform clock) against the independent numpy bisection: same numbers of
    tetrahedra, vertices and edges, the same sorted vertex degrees, and the same set of tetrahedron centroids,
    level by level; zero hanging edges in the numpy version.  Kuhn torus and the pre-subdivided Poisson start.
 2. Staggered clocks (absolute counter, any offset, any schedule): the mesh at every generation boundary is the
    uniform mesh (same centroid set).
 3. Rule 2: one red refinement (Bey) of a tagged tetrahedron equals three levels of rule 1 (exact arithmetic).
 4. Wave rule: the fast potential recurrence in fronts.c against a direct link-pulse implementation of the
    scattering transport rule, and exact conservation of sum a^2.
"""
import itertools, json, os, subprocess, sys
from fractions import Fraction
import numpy as np
from scipy.spatial import cKDTree
from meshlib import read_start, bisect_level, vertex_graph_edges, read_graph, mi, write_graph, centroids, red_level, dual_graph_edges, kuhn_torus
from frontlib import load, front_stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); TMP = os.path.join(OUT, "selftest"); os.makedirs(TMP, exist_ok=True)
ok_all = True


def report(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def grow(start, prefix, *args):
    r = subprocess.run([f"{HERE}/grow", f"{OUT}/{start}.start", f"{TMP}/{prefix}", *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return [json.loads(l) for l in r.stdout.strip().split("\n")]


def centroid_set(X, tets, box):
    return centroids(X, tets, box)


def centroid_file(path, box):
    return np.fromfile(path, np.float32).reshape(-1, 3).astype(float) % box


def same_centroids(a, b, box=None):
    """Same point sets: equal counts and every point of each has a partner in the other within 1e-5 box."""
    if a.shape != b.shape:
        return False
    box = box or max(a.max(), b.max())
    tol = 1e-5 * box
    return cKDTree(b % box, boxsize=box * (1 + 1e-12)).query(a % box)[0].max() < tol and cKDTree(a % box, boxsize=box * (1 + 1e-12)).query(b % box)[0].max() < tol


# ---- 1. grow.c against numpy, uniform
for start, levels in (("kuhn3", 9), ("poisson", 5)):
    X, tets, types, _, _, box = read_start(f"{OUT}/{start}.start")
    X = X.astype(float); tets = tets.astype(np.int64); nv = len(X)
    snaps = grow(start, start, "snaps=" + ",".join(str(l) for l in range(levels + 1)), "check=1", "coords=1")
    good, hang_tot, mids = True, 0, None
    for L in range(levels + 1):
        if L:
            tets, types, nv, hang, X, mids = bisect_level(tets, types, nv, X, box, mids); hang_tot += hang
        a, b = vertex_graph_edges(tets, nv)
        deg = np.sort(np.bincount(np.concatenate([a, b]), minlength=nv))
        s = snaps[L]; n, off, adj = read_graph(f"{TMP}/{start}_{L}.vg")
        good &= s["tets"] == len(tets) and s["vertices"] == nv and s["edges"] == len(a) and s["euler"] == 0
        good &= np.array_equal(np.sort(np.diff(off)), deg)
        good &= same_centroids(centroid_file(f"{TMP}/{start}_{L}.tx", box), centroid_set(X, tets, box), box)
        nd, offd, adjd = read_graph(f"{TMP}/{start}_{L}.dg"); good &= nd == len(tets) and np.all(np.diff(offd) == 4)
    report(f"grow.c = numpy bisection, {start}, levels 0-{levels}", good and hang_tot == 0,
           f"(final {len(tets)} tets, {nv} vertices, hanging edges {hang_tot}, max closure depth {snaps[-1]['max_depth']})")
    uniform_final = centroid_file(f"{TMP}/{start}_{levels}.tx", box) if start == "kuhn3" else None

# ---- 2. staggered clocks reproduce the uniform mesh at generation boundaries
ref = grow("kuhn6", "k6u", "snaps=3,6", "coords=1")
refc = [centroid_file(f"{TMP}/k6u_{i}.tx", 6.0) for i in range(2)]
for label, args in (("A offset 0, falling rate", ["offset=0", "P0=60", "r=1.1"]), ("B offset 0.618, falling rate", ["offset=0.618", "P0=60", "r=1.1"]),
                    ("A offset 0, constant rate", ["offset=0", "P0=60", "r=1"]), ("B2 offset 0.1, falling rate", ["offset=0.1", "P0=60", "r=1.1"])):
    s = grow("kuhn6_ph", "k6s", "snaps=3,4.5,6", "coords=1", "check=1", *args)
    good = same_centroids(centroid_file(f"{TMP}/k6s_0.tx", 6.0), refc[0], 6.0) and same_centroids(centroid_file(f"{TMP}/k6s_2.tx", 6.0), refc[1], 6.0)
    report(f"staggered mesh at generation boundaries = uniform mesh ({label})", good and s[1]["gen_max"] - s[1]["gen_min"] <= 1,
           f"(mid-period: {s[1]['tets']} tets, generations {s[1]['gen_min']}-{s[1]['gen_max']}, forced share {s[2]['forced']/(s[2]['forced']+s[2]['own']):.2f}, depth {s[2]['max_depth']})")
s = grow("kuhn6_ph", "k6c", "snaps=3,6", "coords=1", "check=1", "clock=reset", "P0=60", "r=1.1")
report("reset-at-birth clock runs and stays a valid mesh", s[-1]["euler"] == 0, f"({s[-1]['tets']} tets at nominal generation 6; uniform would have {1296*64})")
s = grow("poisson", "prand", "mode=random", "clock=reset", "snaps=0", "nsnaps=96048,384192", "check=1", "seed=31")
report("random-edge ablation keeps a valid mesh", s[-1]["euler"] == 0, f"({s[-1]['tets']} tets, largest ring {s[-1]['max_ring']}, worst shape {s[-1]['shape_eta_min']:.4f})")

# ---- 3. rule 2 (Bey red refinement) = three levels of rule 1
def F(*x):
    return tuple(Fraction(v) for v in x)


def midp(a, b):
    return tuple((p + q) / 2 for p, q in zip(a, b))


def nvb3(t, g):
    cur = [(t, g)]
    for _ in range(3):
        nxt = []
        for (x0, x1, x2, x3), gg in cur:
            z = midp(x0, x3)
            nxt.append(((x0, z, x1, x2), (gg + 1) % 3))
            nxt.append(((x3, z, x2, x1) if gg == 0 else (x3, z, x1, x2), (gg + 1) % 3))
        cur = nxt
    return sorted(tuple(sorted(t)) for t, _ in cur)


def bey(t):
    x0, x1, x2, x3 = t
    m = lambda a, b: midp(a, b)
    x01, x02, x03, x12, x13, x23 = m(x0, x1), m(x0, x2), m(x0, x3), m(x1, x2), m(x1, x3), m(x2, x3)
    kids = [(x0, x01, x02, x03), (x01, x1, x12, x13), (x02, x12, x2, x23), (x03, x13, x23, x3),
            (x01, x02, x03, x13), (x01, x02, x12, x13), (x02, x03, x13, x23), (x02, x12, x13, x23)]
    return sorted(tuple(sorted(k)) for k in kids)


tet = (F(0, 0, 0), F(1, 0, 0), F(1, 1, 0), F(1, 1, 1))
gen = (F(0, 0, 0), F(3, 1, 0), F(1, 4, 1), F(2, 1, 5))
res = {g: (nvb3(tet, g) == bey(tet), nvb3(gen, g) == bey(gen)) for g in range(3)}
print(f"INFO  rule 2 (Bey red refinement) equals 3 levels of rule 1?  type 0: {res[0]}, type 1: {res[1]}, type 2: {res[2]} "
      f"(Kuhn simplex, generic simplex).  The recorded prediction said equal for type 0.", flush=True)
# code check of the red refinement used for rule 2: on a Kuhn torus it must give the Kuhn torus of half the spacing
Xk, Tk = kuhn_torus(3); T2, nv2, X2 = red_level(Tk, len(Xk), Xk, 3.0)
Xr, Tr = kuhn_torus(6)
ok = same_centroids(centroids(X2, T2, 3.0), centroids(Xr / 2.0, Tr, 3.0), 3.0)
a, b = dual_graph_edges(T2)
report("red refinement (numpy): Kuhn torus -> Kuhn torus of half spacing, conforming", ok and len(a) == 2 * len(T2), f"({len(T2)} tets)")

# ---- 4. wave rule: potential recurrence against explicit link pulses
n, off, adj = read_graph(f"{TMP}/kuhn3_6.vg")
deg = np.diff(off); src = np.repeat(np.arange(n), deg)
order = np.lexsort((src, adj)); rev = np.empty(len(adj), dtype=np.int64); rev[np.lexsort((adj, src))] = order      # slot of the opposite direction
assert np.all(adj[rev] == src) and np.all(src[rev] == adj)
rng = np.random.default_rng(3); phi = np.zeros(n); phi[rng.integers(n)] = 1.0
for _ in range(4):
    phi = np.bincount(src, weights=phi[adj], minlength=n) / deg
a = np.repeat(phi / 2, deg)                       # incoming pulse on every link slot of cell i (zero flux)
nbmean = lambda x: np.bincount(src, weights=x[adj], minlength=n) / deg
e0 = float((a * a).sum()); pred = [phi.copy(), nbmean(phi)]; worst = 0.0       # recurrence: s(0) = phi, s(1) = neighbour mean
for t in range(40):
    s_now = 2 * np.bincount(src, weights=a, minlength=n) / deg        # potential carried by the pulses at tick t
    if t >= 2:
        pred.append(2 * nbmean(pred[-1]) - pred[-2])
    worst = max(worst, float(np.abs(s_now - pred[t]).max()))
    b = s_now[src] - a                                                # scattered pulse sent back along each slot's link
    a = np.empty_like(a); a[rev] = b                                  # one hop: it arrives on the neighbour's slot for that link
report("wave rule: potential recurrence = link-pulse transport; sum a^2 conserved", worst < 1e-12 and abs(float((a * a).sum()) - e0) < 1e-12 * e0,
       f"(max difference {worst:.1e}, energy drift {abs(float((a*a).sum())-e0)/e0:.1e})")

# ---- 5. front measurement on a known case: simple cubic lattice (speed 1/sqrt(3), hop sphere = octahedron)
L = 64; idx = np.arange(L ** 3).reshape(L, L, L)
write_graph(f"{TMP}/cubic.vg", L ** 3, np.concatenate([idx.ravel()] * 3), np.concatenate([np.roll(idx, -1, a).ravel() for a in range(3)]))
np.stack(np.meshgrid(*[np.arange(L)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.float32).tofile(f"{TMP}/cubic.vx")
w = json.loads(subprocess.run([f"{HERE}/fronts", f"{TMP}/cubic.vg", f"{TMP}/cubic.vx", "box=64", "centre=32,32,32", "mode=wave", "sigma=3", "rec=4,6"], capture_output=True, text=True, check=True).stdout)
speed = (w["records"][1]["mean_r"] - w["records"][0]["mean_r"]) / (w["records"][1]["tick"] - w["records"][0]["tick"])
h = json.loads(subprocess.run([f"{HERE}/fronts", f"{TMP}/cubic.vg", f"{TMP}/cubic.vx", "box=64", "centre=32,32,32", "mode=hop"], capture_output=True, text=True, check=True).stdout)["shells"][-1]
report("fronts.c on a cubic lattice: wave speed 1/sqrt(3), hop sphere max/min sqrt(3)", abs(speed * 3 ** 0.5 - 1) < 0.01 and abs(h["raw_max_over_min"] / 3 ** 0.5 - 1) < 0.01,
       f"(speed {speed:.4f} vs {3**-0.5:.4f}; hop sphere {h['raw_max_over_min']:.3f} vs {3**0.5:.3f})")

print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
