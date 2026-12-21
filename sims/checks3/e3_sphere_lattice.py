# Experiment 3: which waves does an elastic lattice of spheres carry, and are any of them the two
# transverse stretch-and-squeeze polarisations (+ and x) of a gravitational wave?
import numpy as np
rng = np.random.default_rng(1)
# ---------- (a) fcc lattice, central springs to the 12 nearest neighbours (K = m = nearest-neighbour distance = 1)
nn = np.array([(1,1,0),(1,-1,0),(-1,1,0),(-1,-1,0),(1,0,1),(1,0,-1),(-1,0,1),(-1,0,-1),(0,1,1),(0,1,-1),(0,-1,1),(0,-1,-1)])/np.sqrt(2)
nnn = np.array([(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)])*np.sqrt(2)     # second neighbours (cube edge)
def dyn(k, K2=0.0):
    Dm = np.zeros((3, 3))
    for r in nn:  Dm += np.outer(r, r)/(r@r)*(1 - np.cos(k@r))
    for r in nnn: Dm += K2*np.outer(r, r)/(r@r)*(1 - np.cos(k@r))
    return Dm
def modes(khat, kmag=1e-3, K2=0.0):
    w2, e = np.linalg.eigh(dyn(kmag*khat, K2)); return np.sqrt(w2)/kmag, e.T          # speeds, polarisation vectors
def gw_content(khat, e):
    # strain of a displacement plane wave: eps_ij ~ (k_i e_j + k_j e_i)/2.  Project on the six polarisation classes
    # of a metric wave travelling along khat: plus, cross (TT, what GR has), breathing, longitudinal, vector-x, vector-y.
    a = np.cross(khat, [0.3, -0.5, 0.8]); p = a/np.linalg.norm(a); q = np.cross(khat, p)
    eps = (np.outer(khat, e) + np.outer(e, khat))/2
    basis = dict(plus=np.outer(p,p)-np.outer(q,q), cross=np.outer(p,q)+np.outer(q,p), breathing=np.outer(p,p)+np.outer(q,q),
                 longitudinal=np.sqrt(2)*np.outer(khat,khat), vector_x=np.outer(p,khat)+np.outer(khat,p), vector_y=np.outer(q,khat)+np.outer(khat,q))
    tot = (eps*eps).sum(); return {n: float((eps*b).sum()**2/2/tot) for n, b in basis.items()}
print("(a) fcc lattice of spheres with nearest-neighbour springs: three acoustic branches (speeds in units a*sqrt(K/m))")
for name, kh in (("[100]", [1,0,0]), ("[110]", [1,1,0]), ("[111]", [1,1,1])):
    kh = np.array(kh, float); kh /= np.linalg.norm(kh); c, e = modes(kh)
    print(f"  k along {name}: speeds {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
    for ci, ei in zip(c, e):
        g = gw_content(kh, ei); print(f"      speed {ci:.4f}: e.k = {abs(ei@kh):.3f};  strain content  plus {g['plus']:.1e}  cross {g['cross']:.1e}  breathing {g['breathing']:.1e}  longitudinal {g['longitudinal']:.3f}  vector {g['vector_x']+g['vector_y']:.3f}")
S = []; worst = 0
for _ in range(4000):
    kh = rng.normal(size=3); kh /= np.linalg.norm(kh); c, e = modes(kh); S.append(c)
    for ei in e: g = gw_content(kh, ei); worst = max(worst, g['plus'] + g['cross'] + g['breathing'])
S = np.array(S)
print(f"  4000 random directions: slow shear {S[:,0].min():.4f}..{S[:,0].max():.4f}, fast shear {S[:,1].min():.4f}..{S[:,1].max():.4f}, compression {S[:,2].min():.4f}..{S[:,2].max():.4f}")
print(f"  largest plus+cross+breathing strain fraction in any mode, any direction: {worst:.2e}   (identically zero: a displacement wave has strain only in components containing k)")
print(f"  shear speed varies with direction by a factor {S[:,:2].max()/S[:,:2].min():.3f}; compression by {S[:,2].max()/S[:,2].min():.3f}")
# ---------- (b) can second-neighbour springs make it isotropic?  scan K2
best = None
for K2 in np.linspace(0, 2, 81):
    c = np.array([modes(kh/np.linalg.norm(kh), K2=K2)[0] for kh in rng.normal(size=(300, 3))])
    an = max(c[:, :2].max()/c[:, :2].min(), c[:, 2].max()/c[:, 2].min()) - 1
    if best is None or an < best[1]: best = (K2, an, c)
K2, an, c = best
print(f"(b) with second-neighbour springs K2 = {K2:.3f} K the lattice is isotropic at long wavelength (speed spread {an:.1e}):")
print(f"      shear {c[:,:2].mean():.4f}, compression {c[:,2].mean():.4f}, ratio {c[:,2].mean()/c[:,:2].mean():.4f}  (sqrt(3) = {np.sqrt(3):.4f}: central forces force lambda = mu)")
# dispersion (speed depends on wavelength): shear along [100], NN lattice
kh = np.array([1., 0, 0])
print("    dispersion, shear wave along [100]:  wavelength (in a)  speed/speed(long wave)")
c0 = modes(kh, 1e-4)[0][0]
for lam in (1000, 100, 30, 10, 5):
    print(f"        {lam:6d}   {modes(kh, 2*np.pi/lam)[0][0]/c0:.6f}")
# ---------- (c) if each sphere can also change SHAPE: a symmetric traceless tensor Q_ij per cell (5 components),
# energy (L1/2)(d_k Q_ij)^2 + (L2/2)(d_j Q_ij)^2.  Mode speeds for k along z.
def qmodes(L1, L2, kh=np.array([0, 0, 1.])):
    a = np.cross(kh, [0.3, -0.5, 0.8]); p = a/np.linalg.norm(a); q = np.cross(kh, p)
    B = [(np.outer(p,p)-np.outer(q,q))/np.sqrt(2), (np.outer(p,q)+np.outer(q,p))/np.sqrt(2), (np.outer(p,kh)+np.outer(kh,p))/np.sqrt(2),
         (np.outer(q,kh)+np.outer(kh,q))/np.sqrt(2), (3*np.outer(kh,kh)-np.eye(3))/np.sqrt(6)]
    M = np.array([[L1*(a_*b_).sum() + L2*(a_@kh)@(b_@kh) for b_ in B] for a_ in B]); return np.sqrt(np.diag(M)), np.abs(M - np.diag(np.diag(M))).max()
for L1, L2 in ((1, 0), (1, 1)):
    s, off = qmodes(L1, L2)
    print(f"(c) sphere-shape (tensor) waves, L1 = {L1}, L2 = {L2}: speeds  plus {s[0]:.4f}  cross {s[1]:.4f}  vector {s[2]:.4f} {s[3]:.4f}  scalar {s[4]:.4f}   (off-diagonal {off:.1e})")
print("    analytic: plus/cross sqrt(L1); vector sqrt(L1 + L2/2); scalar sqrt(L1 + 2 L2/3)")
