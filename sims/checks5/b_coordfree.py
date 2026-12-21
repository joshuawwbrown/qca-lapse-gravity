# Probe only: coordinate-free growth from a 3D kNN graph (coordinates thrown away after the start).
# G2  = edge subdivision: pick cell v, random neighbour w, ring C = common neighbours; new cell x ~ {v, w} + C; edge v-w removed.
# G2e = G2 + local degree cap: an over-degree node drops the edge with the smallest ring (>=3 common neighbours), a crude 3->2 flip.
import numpy as np, sys, time
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path, connected_components
rng = np.random.default_rng(2); N0 = 20000; k = 10
P = rng.random((N0, 3)); idx = cKDTree(P, boxsize=1.0).query(P, k=k+1)[1]
def run(cap, Nend_list):
    adj = [set() for _ in range(N0)]
    for i in range(N0):
        for j in idx[i, 1:]: adj[i].add(int(j)); adj[int(j)].add(i)
    lm = rng.choice(N0, 220, replace=False); D0 = None; out = []
    def measure():
        nonlocal D0
        n = len(adj); r = np.fromiter((i for i in range(n) for _ in adj[i]), dtype=np.int64); c = np.fromiter((j for i in range(n) for j in adj[i]), dtype=np.int64)
        A = csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(n, n)); deg = np.asarray(A.sum(1)).ravel()
        D = shortest_path(A, method='D', unweighted=True, indices=lm[:20]); Dl = D[:, lm[20:]].ravel()
        V = np.array([(D <= h).sum(1).mean() for h in range(1, 40)]); ok = np.where(V < 0.25*n)[0]; h = ok[-1]          # slope below 25 % filling
        sl = np.log(V[h]/V[h//2])/np.log((h+1)/(h//2+1))
        if D0 is None: D0 = Dl
        m = D0 > 4
        print(f"   N={n:8d} deg mean {deg.mean():5.2f} sd {deg.std():5.2f} max {int(deg.max()):5d} comps {connected_components(A)[0]} | ball slope (n={h//2+1}..{h+1}) {sl:.2f} | "
              f"hop ratio {np.mean(Dl[m]/D0[m]):.3f} vs N^(1/3) {(n/N0)**(1/3):.3f}; diameter probe {D[np.isfinite(D)].max():.0f}", flush=True)
    measure()
    for Nend in Nend_list:
        while len(adj) < Nend:
            n = len(adj); v = int(rng.integers(n)); w = list(adj[v])[int(rng.integers(len(adj[v])))]; C = adj[v] & adj[w]
            adj[v].discard(w); adj[w].discard(v); x = n; adj.append(set(C) | {v, w})
            for u in adj[x]: adj[u].add(x)
            if cap:
                for u in list(adj[x]):
                    while len(adj[u]) > cap:
                        best = None; bs = 99
                        for y in adj[u]:
                            s = len(adj[u] & adj[y])
                            if 3 <= s < bs and len(adj[y]) > 6: best, bs = y, s
                        if best is None: break
                        adj[u].discard(best); adj[best].discard(u)
        measure()
for name, cap in (("G2: edge subdivision only", 0), ("G2e: subdivision + degree cap 14", 14)):
    t0 = time.time(); print(name); run(cap, (40000, 160000, 640000)); print(f"   time {time.time()-t0:.0f}s")
