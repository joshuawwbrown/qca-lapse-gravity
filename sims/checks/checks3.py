import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.spatial import cKDTree
from scipy.integrate import solve_ivp
rng = np.random.default_rng(5)

print("=== C2b. 2D random geometric graph, 40000 nodes, radially binned ===")
N = 40000
pts = rng.random((N * 2, 2)) * 2 - 1
pts = pts[(pts**2).sum(1) < 1][:N]; N = len(pts)
tree = cKDTree(pts)
rad = 2.2 * np.sqrt(np.pi / N)
pairs = tree.query_pairs(rad, output_type="ndarray")
A = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N, N)); A = (A + A.T).tocsr()
deg = np.asarray(A.sum(1)).ravel()
rr = np.sqrt((pts**2).sum(1))
sinkset = rr < 2 * rad
rim = rr > 0.9
fixed = rim | sinkset
val = np.where(rim, 1.0, 0.0)
free = ~fixed & (deg > 0)
Lap = (A - sp.diags(deg)).tocsr()
rhs = -Lap[:, fixed] @ val[fixed]
n = val.copy(); n[free] = spl.spsolve(Lap[free][:, free].tocsc(), rhs[free])
edges = np.geomspace(3 * rad, 0.85, 14)
rc, nc = [], []
for k in range(len(edges) - 1):
    m = (rr >= edges[k]) & (rr < edges[k + 1])
    rc.append(rr[m].mean()); nc.append(n[m].mean())
rc, nc = np.array(rc), np.array(nc)
bl = np.polyfit(np.log(rc), nc, 1); bi = np.polyfit(1 / rc, nc, 1)
print(f"r range {rc[0]:.3f}..{rc[-1]:.3f}; ln r fit rms resid={np.std(nc-np.polyval(bl,np.log(rc))):.5f}; 1/r fit rms resid={np.std(nc-np.polyval(bi,1/rc)):.5f}")

print()
print("=== E. light deflection for refractive index N = 1 + k*a/r (a = GM/c^2), b = 1000 a ===")
def deflect(k, b=1000.0, a=1.0):
    def Nf(x, y):
        r = np.hypot(x, y); return 1 + k * a / r
    def rhs(s, u):
        x, y, tx, ty = u
        r = np.hypot(x, y); Nn = 1 + k * a / r
        gx, gy = -k * a * x / r**3, -k * a * y / r**3
        g_dot_t = gx * tx + gy * ty
        return [tx, ty, (gx - g_dot_t * tx) / Nn, (gy - g_dot_t * ty) / Nn]
    sol = solve_ivp(rhs, [0, 4e6], [-2e6, b, 1.0, 0.0], rtol=1e-11, atol=1e-13, method="DOP853")
    tx, ty = sol.y[2, -1], sol.y[3, -1]
    return -np.arctan2(ty, tx)
for k, label in ((1, "light speed ~ clock rate f (one factor)"), (2, "light speed ~ f^2 (two factors)")):
    d = deflect(k)
    print(f"k={k} [{label}]: deflection*b/a = {d*1000:.4f}  (GR: 4, Newtonian/1911 value: 2)")

print()
print("=== F. perihelion advance, H = sqrt(f^4 p^2 + m^2 f^2), clock rate f(r) ===")
def advance(fkind, a=1.0, rp=3000.0, e=0.3):
    def f_df(r):
        if fkind == "linear": return 1 - a / r, a / r**2
        return np.exp(-a / r), np.exp(-a / r) * a / r**2
    def rhs(t, u):
        x, y, px, py = u
        r = np.hypot(x, y); f, df = f_df(r)
        p2 = px * px + py * py
        H = np.sqrt(f**4 * p2 + f**2)
        dHdf = (4 * f**3 * p2 + 2 * f) / (2 * H)
        return [f**4 * px / H, f**4 * py / H, -dHdf * df * x / r, -dHdf * df * y / r]
    # start at perihelion with Newtonian speed for eccentricity e
    v = np.sqrt(a * (1 + e) / rp)
    u0 = [rp, 0.0, 0.0, v]
    def ev(t, u): return u[0] * u[2] + u[1] * u[3]     # r.p = 0 at apsides
    ev.direction = 1                                    # perihelion: r.p goes - to +
    T = 2 * np.pi * np.sqrt((rp / (1 - e))**3 / a)
    sol = solve_ivp(rhs, [0, 6.3 * T], u0, events=ev, rtol=1e-12, atol=1e-12, method="DOP853")
    ang = np.unwrap(np.arctan2(sol.y_events[0][:, 1], sol.y_events[0][:, 0]))
    ang = ang[np.abs(sol.t_events[0]) > 0.1 * T]
    per = np.diff(ang).mean() if len(ang) > 1 else ang[0]
    per = (ang[-1] - 0.0) / len(ang)
    # actual orbit elements from the r extremes
    r = np.hypot(sol.y[0], sol.y[1]); rmin, rmax = r.min(), r.max()
    semilatus = 2 * rmin * rmax / (rmin + rmax)
    return per, 6 * np.pi * a / semilatus
for kind in ("linear", "exp"):
    per, gr = advance(kind)
    print(f"f = {'1 - a/r' if kind=='linear' else 'exp(-a/r)'}: advance/orbit = {per:.6e} rad; GR 6*pi*a/p = {gr:.6e}; ratio = {per/gr:.4f}")

print()
print("=== G. 1D Dirac quantum walk (checkerboard with amplitudes), coin angle theta(x)=theta0*(1+g x) ===")
def qwalk(theta0, g, steps=800, L=8192, sigma=120.0):
    x = np.arange(L) - L // 2
    env = np.exp(-x**2 / (4 * sigma**2))
    psiR = env / np.sqrt(2); psiL = env / np.sqrt(2)
    nrm = np.sqrt((abs(psiR)**2 + abs(psiL)**2).sum()); psiR, psiL = psiR / nrm, psiL / nrm
    th = theta0 * (1 + g * x); c, s = np.cos(th), np.sin(th)
    xs = []
    for t in range(steps + 1):
        if t % 200 == 0:
            xs.append((t, float(((abs(psiR)**2 + abs(psiL)**2) * x).sum())))
        a = c * psiR - 1j * s * psiL
        b = -1j * s * psiR + c * psiL
        psiR = np.roll(a, 1); psiL = np.roll(b, -1)
    return xs
g = 1e-4
for th0 in (0.05, 0.1, 0.2):
    xs = qwalk(th0, g)
    t, xm = xs[-1]
    acc = 2 * xm / t**2
    print(f"theta0={th0}: <x> at t={t}: {xm:.2f}; fitted accel = {acc:.3e}; -g*theta0/tan(theta0) = {-g*th0/np.tan(th0):.3e}  (-g = {-g:.1e})")
