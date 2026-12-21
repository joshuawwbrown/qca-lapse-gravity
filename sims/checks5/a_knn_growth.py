# Feasibility check for the growth plan (NOT the simulation): kNN graph on scaffold points in a unit 3-torus.
# Global kNN rebuild each step = idealised version of the plan's "local kNN rebuild".
import numpy as np, time, sys
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path, connected_components
rng = np.random.default_rng(1)
def graph(P, k):
    t = cKDTree(P, boxsize=1.0); d, idx = t.query(P, k=k+1)
    n = len(P); r = np.repeat(np.arange(n), k); c = idx[:, 1:].ravel()
    A = csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n)); A = ((A + A.T) > 0).astype(np.float32)
    return A, d, t
def stats(P, k, LM, tag, D0=None):
    A, d, t = graph(P, k); n = len(P); deg = np.asarray(A.sum(1)).ravel()
    ncomp = connected_components(A, directed=False)[0]
    src = t.query(LM[:20])[1]; tgt = t.query(LM[20:])[1]
    D = shortest_path(A, method='D', unweighted=True, indices=src)[:, tgt].ravel()
    g = 8; cnt = np.bincount((np.floor(P*g).astype(int) @ np.array([g*g, g, 1])), minlength=g**3)
    ex = cnt.var()/cnt.mean()**2 - 1/cnt.mean()                    # excess (non-Poisson) relative count variance in 1/512 boxes
    nn = d[:, 1].mean()/(0.554*n**(-1/3))                          # mean nearest-neighbour distance / Poisson value
    tri = (A.multiply(A @ A)).sum(1).A.ravel(); cc = (tri/np.maximum(deg*(deg-1), 1)).mean()
    s = f"{tag:28s} N={n:7d} deg mean {deg.mean():5.2f} sd {deg.std():4.2f} max {int(deg.max()):3d} comps {ncomp:3d} clust {cc:.3f} NN/Poisson {nn:.2f} excess count var {ex:+.3f} (rms {np.sqrt(max(ex,0)):.2f})"
    if D0 is not None:
        m = np.isfinite(D) & (D0 > 4); r = D[m]/D0[m]
        s += f" | hop ratio mean {r.mean():.3f} sd over pairs {r.std():.3f}; N^(1/3) ratio {(n/N0)**(1/3):.3f}"
    print(s, flush=True); return D, A
def grow(P, lam, mu, c, Nend, k, mode="offset"):
    while len(P) < Nend:
        t = cKDTree(P, boxsize=1.0); d, _ = t.query(P, k=k+1)
        if mu > 0: keep = rng.random(len(P)) > mu; P, d = P[keep], d[keep]
        par = rng.random(len(P)) < lam
        u = rng.normal(size=(par.sum(), 3)); u /= np.linalg.norm(u, axis=1)[:, None]
        if mode == "offset": off = c*d[par, 1][:, None]*u          # offset = c x parent's nearest-neighbour distance
        else: off = c*d[par, k][:, None]*u*rng.random((par.sum(), 1))**(1/3)   # uniform in the parent's kNN ball
        P = np.vstack([P, (P[par] + off) % 1.0])
    return P
N0 = 20000; k = int(sys.argv[1]) if len(sys.argv) > 1 else 7
P0 = rng.random((N0, 3)); LM = rng.random((220, 3))
D0, A0 = stats(P0, k, LM, "start (Poisson)")
print(f"   landmark hop distances at start: mean {D0.mean():.1f}, max {D0.max():.0f} (integers)")
# dimension estimators at the stated size
n = N0; src = rng.choice(n, 30, replace=False)
D = shortest_path(A0, method='D', unweighted=True, indices=src); V = np.array([(D <= h).sum(1).mean() for h in range(1, 16)])
print("   ball volume V(n), n=1..15:", " ".join(f"{v:.0f}" for v in V))
print("   local Hausdorff slope dlnV/dln n between n and n+1:", " ".join(f"{np.log(V[i+1]/V[i])/np.log((i+2)/(i+1)):.2f}" for i in range(11)))
deg = np.asarray(A0.sum(1)).ravel(); W = (A0.multiply(1/deg[:, None])).tocsr().T.tocsr()     # column-stochastic
ret = []
for s in src[:20]:
    p = np.zeros(n); p[s] = 1; r = []
    for tt in range(1, 257):
        p = 0.5*p + 0.5*(W @ p); r.append(p[s])                    # lazy walk, exact propagation
    ret.append(r)
ret = np.mean(ret, 0); ts = np.array([4, 8, 16, 32, 64, 128, 256])
print("   lazy-walk return prob at t=", ts, ":", " ".join(f"{ret[t-1]:.2e}" for t in ts), f"(uniform floor 1/N = {1/n:.1e})")
print("   spectral dimension -2 dlnP/dlnt between successive t:", " ".join(f"{-2*np.log(ret[ts[i+1]-1]/ret[ts[i]-1])/np.log(2):.2f}" for i in range(len(ts)-1)))
t0 = time.time()
for tag, lam, mu, c, mode in (("birth, offset 0.5 NN dist", 0.05, 0, 0.5, "offset"), ("birth, offset 0.1 NN dist", 0.05, 0, 0.1, "offset"),
                              ("birth, uniform in kNN ball", 0.05, 0, 1.0, "ball"), ("birth 0.15 death 0.10, ball", 0.15, 0.10, 1.0, "ball")):
    P = P0.copy()
    for Nend in (40000, 160000):
        P = grow(P, lam, mu, c, Nend, k, mode); stats(P, k, LM, tag, D0)
stats(rng.random((160000, 3)), k, LM, "CONTROL fresh Poisson, no growth", D0)
print(f"time {time.time()-t0:.0f}s")
