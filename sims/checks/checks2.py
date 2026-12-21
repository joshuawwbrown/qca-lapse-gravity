import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.spatial import cKDTree
from scipy.integrate import solve_ivp
rng = np.random.default_rng(2)

print("=== C1. 3D lattice, steady diffusion, point sink at centre, n=1 on outer boundary ===")
def lattice3d(L, p=0.0):
    N = L**3
    idx = np.arange(N).reshape(L, L, L)
    c = L // 2
    X, Y, Z = np.meshgrid(*(np.arange(L) - c,) * 3, indexing="ij")
    r = np.sqrt(X**2 + Y**2 + Z**2).ravel()
    rows, cols = [], []
    for ax in range(3):
        a = np.take(idx, np.arange(L - 1), axis=ax).ravel()
        b = np.take(idx, np.arange(1, L), axis=ax).ravel()
        rows += [a, b]; cols += [b, a]
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    Lap = A - sp.diags(deg)
    fixed = (r > c - 0.5) | (r == 0)
    val = np.where(r == 0, 0.0, 1.0)
    free = ~fixed
    M = (Lap - p * sp.eye(N)).tocsr()
    rhs = -p * np.ones(N) - M[:, fixed] @ val[fixed]
    n = val.copy()
    n[free] = spl.spsolve(M[free][:, free].tocsc(), rhs[free])
    return r, n, free, c

r, n, free, c = lattice3d(61)
m = free & (r > 3) & (r < 0.6 * c)
A = np.vstack([np.ones(m.sum()), 1 / r[m]]).T
coef, res, *_ = np.linalg.lstsq(A, n[m], rcond=None)
pred = A @ coef
print(f"Laplace case: fit n = {coef[0]:.4f} + ({coef[1]:.4f})/r ; max |resid| = {np.abs(pred-n[m]).max():.2e}")
# alternative: log fit to show it is not logarithmic
A2 = np.vstack([np.ones(m.sum()), np.log(r[m])]).T
c2 = np.linalg.lstsq(A2, n[m], rcond=None)[0]
print(f"   (for contrast, best a+b ln r fit: max |resid| = {np.abs(A2@c2-n[m]).max():.2e})")

for p in (0.01, 0.04):
    r, n, free, c = lattice3d(61, p)
    m = free & (r > 3) & (r < 0.6 * c)
    y = np.log((1 - n[m]) * r[m])
    s, i0 = np.polyfit(r[m], y, 1)
    print(f"injection p(1-n), p={p}: 1-n ~ exp(-r/lam)/r with fitted lam={-1/s:.2f}; sqrt(D/p)=1/sqrt(p)={1/np.sqrt(p):.2f}")

print()
print("=== C2. 2D random geometric graph (no grid), sink at centre, n=1 at rim ===")
N = 6000
pts = rng.random((N * 2, 2)) * 2 - 1
pts = pts[(pts**2).sum(1) < 1][:N]; N = len(pts)
R = 1.0
tree = cKDTree(pts)
rad = 2.2 * np.sqrt(np.pi / N)          # ~ 15 neighbours on average
pairs = tree.query_pairs(rad, output_type="ndarray")
A = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N, N))
A = (A + A.T).tocsr()
deg = np.asarray(A.sum(1)).ravel()
print(f"nodes={N}, mean degree={deg.mean():.1f}, isolated={np.sum(deg==0)}")
rr = np.sqrt((pts**2).sum(1))
sink = np.argmin(rr)
rim = rr > 0.9
fixed = rim.copy(); fixed[sink] = True
val = np.where(rim, 1.0, 0.0); val[sink] = 0.0
free = ~fixed & (deg > 0)
Lap = (A - sp.diags(deg)).tocsr()
rhs = -Lap[:, fixed] @ val[fixed]
nlin = val.copy()
nlin[free] = spl.spsolve(Lap[free][:, free].tocsc(), rhs[free])
m = free & (rr > 3 * rad) & (rr < 0.8)
bl = np.polyfit(np.log(rr[m]), nlin[m], 1)
bi = np.polyfit(1 / rr[m], nlin[m], 1)
print(f"graph-Laplacian solve: n vs ln r fit rms resid={np.std(nlin[m]-np.polyval(bl,np.log(rr[m]))):.4f}; "
      f"n vs 1/r fit rms resid={np.std(nlin[m]-np.polyval(bi,1/rr[m])):.4f}")
print(f"   => 2D gives logarithmic potential, flux ~ 1/r (slope {bl[0]:.3f} per ln r)")

print()
print("=== C3. Monte Carlo of the spec's rule (0/1 occupancy, async, pass to a random UNFUNDED neighbour) on a smaller 2D graph ===")
N = 1500
pts = rng.random((N * 2, 2)) * 2 - 1
pts = pts[(pts**2).sum(1) < 1][:N]; N = len(pts)
tree = cKDTree(pts)
rad = 2.2 * np.sqrt(np.pi / N)
pairs = tree.query_pairs(rad, output_type="ndarray")
nb = [[] for _ in range(N)]
for i, j in pairs:
    nb[i].append(int(j)); nb[j].append(int(i))
rr = np.sqrt((pts**2).sum(1))
sink = int(np.argmin(rr))
rim = rr > 0.9
rimset = set(np.where(rim)[0].tolist())
occ = [1 if rim[i] else 0 for i in range(N)]
acc = np.zeros(N); nsamp = 0
import random
random.seed(3)
steps = 9_000_000; burn = 3_000_000
absorbed = 0
for s in range(steps):
    i = random.randrange(N)
    if occ[i]:
        empt = [j for j in nb[i] if not occ[j]]
        if empt:
            j = random.choice(empt)
            if i not in rimset:
                occ[i] = 0          # rim cells are refilled instantly (reservoir)
            if j == sink:
                if s >= burn: absorbed += 1   # event pending at sink: T destroyed
            else:
                occ[j] = 1
    if s >= burn and s % N == 0:
        acc += occ; nsamp += 1
nmc = acc / nsamp
m = (~rim) & (rr > 2 * rad) & (rr < 0.8)
bl = np.polyfit(np.log(rr[m]), nmc[m], 1)
bi = np.polyfit(1 / rr[m], nmc[m], 1)
bins = np.array([0.1, 0.15, 0.22, 0.33, 0.5, 0.75])
print("radial mean occupancy:", [(f"{bins[k]:.2f}-{bins[k+1]:.2f}", round(float(nmc[(rr>=bins[k])&(rr<bins[k+1])].mean()), 3)) for k in range(len(bins)-1)])
print(f"MC: n vs ln r rms resid={np.std(nmc[m]-np.polyval(bl,np.log(rr[m]))):.4f} (slope {bl[0]:.3f}); "
      f"n vs 1/r rms resid={np.std(nmc[m]-np.polyval(bi,1/rr[m])):.4f}; absorbed/sweep={absorbed/((steps-burn)/N):.4f}")

print()
print("=== C4. Erdos-Renyi random graph (no geometry): mean n vs hop distance from sink ===")
N = 20000; k = 8
e = rng.integers(0, N, size=(N * k // 2, 2)); e = e[e[:, 0] != e[:, 1]]
A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(N, N)); A = ((A + A.T) > 0).astype(float).tocsr()
from scipy.sparse.csgraph import shortest_path
d = shortest_path(A, unweighted=True, indices=0)
print("nodes at hop distance 0..:", [int((d == h).sum()) for h in range(0, int(d[np.isfinite(d)].max()) + 1)])
