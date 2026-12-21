import numpy as np
rng = np.random.default_rng(1)

print("=== A. 1D zigzag (classical), c = 1 hop/step ===")
# (i) single symmetric reversal probability q per step
def zigzag(qR, qL, steps, walkers=4000):
    d = np.ones(walkers, dtype=int)        # +1 right, -1 left
    x = np.zeros(walkers)
    flips = np.zeros(walkers)
    for _ in range(steps):
        q = np.where(d > 0, qR, qL)
        f = rng.random(walkers) < q
        d = np.where(f, -d, d)
        flips += f
        x += d
    return x.mean() / steps, flips.mean() / steps

for q in (0.02, 0.1, 0.3):
    v, tick = zigzag(q, q, 20000)
    print(f"symmetric q={q}: mean v={v:+.4f}, ticks/step={tick:.4f}")

# (ii) boost-covariant rule: qR = a/k, qL = a*k (product fixed)
a = 0.02
print("asymmetric rule qR=a/k, qL=a*k, a=0.02:")
for k in (1.0, 1.5, 2.0, 3.0, 5.0):
    v, tick = zigzag(a / k, a * k, 40000)
    print(f"  k={k}: v={v:.4f} (pred {(k*k-1)/(k*k+1):.4f}); "
          f"tick/a={tick/a:.4f}, sqrt(1-v^2)={np.sqrt(1-v*v):.4f}")

# (iii) fixed reversal prob per hop but speed changed by making one direction rarer: i.e. only qL changes
print("naive rule: qR fixed=a, only qL raised (speed 'set by reversal rate'):")
for m in (1, 2, 5, 10):
    v, tick = zigzag(a, a * m, 40000)
    print(f"  qL={m}a: v={v:.4f}; tick/a={tick/a:.4f}, sqrt(1-v^2)={np.sqrt(1-v*v):.4f}")

print()
print("=== D. zigzag whose reversals are caused by T hits (no stored bias) ===")
# 1D: right-moving particle is hit only by left-moving T and vice versa.
# reversal prob per step: moving right -> kappa*nL ; moving left -> kappa*nR
kappa = 0.05
for nR, nL in ((0.5, 0.5), (0.55, 0.45), (0.7, 0.3)):
    v, tick = zigzag(kappa * nL, kappa * nR, 40000)
    print(f"nR={nR}, nL={nL}: particle v={v:+.4f}; T-bath drift (nR-nL)/(nR+nL)={(nR-nL)/(nR+nL):+.4f}")
# memory of initial velocity with symmetric bath
w = 20000
d = np.ones(w, dtype=int); out = []
for t in range(1, 201):
    f = rng.random(w) < kappa * 0.5
    d = np.where(f, -d, d)
    if t in (1, 20, 40, 80, 160, 200):
        out.append((t, d.mean()))
print("symmetric bath, all start moving right; <direction> vs step:", [(t, round(m, 3)) for t, m in out],
      " (pred exp(-2*q*t), q=0.025)")

print()
print("=== B. heading-preserving walk in 3D: speed 1, heading re-randomised w.p. 1/tau per step ===")
tau = 20
w = 20000
def rand_dir(n):
    u = rng.normal(size=(n, 3)); return u / np.linalg.norm(u, axis=1, keepdims=True)
h = rand_dir(w); x = np.zeros((w, 3))
for t in range(1, 2001):
    f = rng.random(w) < 1 / tau
    nh = rand_dir(w)
    h = np.where(f[:, None], nh, h)
    x += h
    if t in (5, 20, 100, 500, 2000):
        r = np.linalg.norm(x, axis=1)
        print(f"t={t}: rms r={np.sqrt((r**2).mean()):.1f}  (ballistic {t}, diffusive sqrt(2*tau*t)={np.sqrt(2*tau*t):.1f}); "
              f"fraction within 5% of front r=ct: {(r > 0.95*t).mean():.4f}")
