# Part 1c.  Single-body tests in 3D (c = 1, a = GM/c^2):  redshift, light bending, Shapiro delay, perihelion advance.
#   (i)  continuum limit of the packet rules = Hamilton's equations of  H = f sqrt(m^2 + f^2 P^2),  f = exp(-a/r):
#            dx/dt = f^2 u            (both-funded hop: own cell and target cell funded)
#            dP/dt = -E (1 + u^2) grad f      (nudge ~ energy x (1 + v^2/c^2), delivered at the cell's tick rate)
#   (ii) the rules themselves on a 3D cubic lattice of cells with random funding (probability f per update, no shared
#        phase), token photons: stored unit heading, three movement timers, one hop per axis when a timer passes 1.
#        The field f = exp(-a/r) is evaluated at the lattice sites (the T layer is not solved here; see p1d).
import numpy as np
from scipy.integrate import solve_ivp
rng = np.random.default_rng(5)
a = 1.0
def f_(x): return np.exp(-a/np.linalg.norm(x))
def gradf(x): r = np.linalg.norm(x); return np.exp(-a/r)*a*x/r**3

# ---------- redshift (rule level): two cell clocks, funded with probability f per update
print("1. gravitational redshift: tick counts of two cell clocks at r1 = 5a, r2 = 50a over 4e8 updates (binomial draw)")
n = 400_000_000; f1, f2 = np.exp(-1/5), np.exp(-1/50)
k1, k2 = rng.binomial(n, f1), rng.binomial(n, f2)
print(f"   measured rate ratio {k1/k2:.6f};  exp(-a/r1 + a/r2) = {f1/f2:.6f};  first-order 1 - a/r1 + a/r2 = {1 - 1/5 + 1/50:.6f}   (weak field: z = GM/rc^2, as GR)")

# ---------- photons, continuum
def photon(b, X, tilt=(0.3, 0.2)):
    d0 = np.array([1.0, tilt[0], tilt[1]]); d0 /= np.linalg.norm(d0)
    e = np.cross(d0, [0, 0, 1.0]); e /= np.linalg.norm(e); e = np.cos(0.7)*e + np.sin(0.7)*np.cross(d0, e)   # impact direction, generic
    x0 = b*e - X*d0
    def rhs(t, y):
        x, P = y[:3], y[3:6]; f = f_(x); Pn = np.linalg.norm(P)
        return np.concatenate([f*f*P/Pn, -2*f*Pn*gradf(x), [f*f]])              # last entry: path length travelled
    ev = lambda t, y: y[:3]@d0 - X
    ev.terminal = True; ev.direction = 1
    s = solve_ivp(rhs, [0, 5*X], np.concatenate([x0, d0, [0.0]]), events=ev, rtol=1e-12, atol=1e-12, method='DOP853')
    P = s.y[3:6, -1]; ang = np.arccos(np.clip(P@d0/np.linalg.norm(P), -1, 1))
    toward = -(P/np.linalg.norm(P))@e                    # > 0: bent toward the mass
    return ang*np.sign(toward), s.t[-1] - s.y[6, -1]      # delay = elapsed time - path length (the bent path's extra length is excluded)
print("\n2. light bending and Shapiro delay, continuum limit of the rules, generic 3D geometry")
print("      b/a        deflection x b/(4a)     one-way delay / [2a ln(4X^2/b^2)]   (X = 1e6 a)")
for b in (1.5e2, 1e3, 1e4):
    X = 1e6; ang, dly = photon(b, X)
    print(f"   {b:8.0f}        {ang*b/4:.5f}                 {dly/(2*np.log(4*X*X/b/b)):.5f}")
print("   (PPN: deflection = (1+gamma)/2 x 4a/b, delay = (1+gamma)/2 x 2a ln(...) -> gamma = 1;  Cassini: gamma - 1 = (2.1 +- 2.3)e-5)")

# ---------- photons, lattice rule level
def lattice_photons(a_, b, X, N=3000, tilt=(0.3, 0.2), weight=2.0, hop_both=True):
    d0 = np.array([1.0, tilt[0], tilt[1]]); d0 /= np.linalg.norm(d0)
    e = np.cross(d0, [0, 0, 1.0]); e /= np.linalg.norm(e); e = np.cos(0.7)*e + np.sin(0.7)*np.cross(d0, e)
    start = b*e - X*d0
    xi = np.rint(start + rng.uniform(-0.5, 0.5, size=(N, 3))).astype(np.int64)
    acc = np.zeros((N, 3)); d = np.tile(d0, (N, 1)); t = np.zeros(N); done = np.zeros(N, bool); tfin = np.zeros(N); path = np.zeros(N)
    fx = lambda p: np.exp(-a_/np.sqrt((p*p).sum(1)))
    eye = np.eye(3, dtype=np.int64); step = 0
    while not done.all():
        step += 1
        fo = fx(xi.astype(float)); own = rng.random(N) < fo                       # own cell funded this update?
        # nudge on an own tick: compare the neighbours' funding fractions along each axis (weight 2 for light = 1 + v^2/c^2)
        g = np.stack([fx((xi + eye[k]).astype(float)) - fx((xi - eye[k]).astype(float)) for k in range(3)], 1)*0.5
        gp = g - (g*d).sum(1)[:, None]*d
        dn = d - weight*gp; dn /= np.linalg.norm(dn, axis=1)[:, None]
        d = np.where(own[:, None], dn, d)
        # movement timers advance on an own tick by the target cell's funding fraction (both-funded hop)
        if hop_both:
            tgt = xi + np.sign(d).astype(np.int64)*(np.abs(d) > 0.5)               # cell ahead (dominant axis)
            adv = fx(tgt.astype(float))
        else: adv = np.ones(N)
        acc += np.where((own & ~done)[:, None], adv[:, None]*d, 0.0); path += np.where(own & ~done, adv, 0.0)
        hop = np.trunc(acc).astype(np.int64); xi += hop; acc -= hop
        prog = xi@d0
        newly = (~done) & (prog >= X); tfin[newly] = step; done |= newly
    ang = np.arccos(np.clip(d@d0, -1, 1))*np.sign(-(d@e))
    return ang, tfin - path            # delay = updates elapsed - distance travelled along the heading
a_, b, X = 2.0, 300.0, 15000.0
ang, tf = lattice_photons(a_, b, X)
ang0, tf0 = lattice_photons(0.0, b, X, N=600)                      # no mass: calibrates the lattice travel time
exp_defl = 4*a_/b*X/np.hypot(X, b); exp_dly = 2*a_*np.log((X + np.hypot(X, b))/(-X + np.hypot(X, b)))
print(f"\n3. the rules on a 3D cubic lattice with random funding (a = {a_} cells, b = {b:.0f} cells, path 2 x {X:.0f} cells, oblique to the axes, 3000 photons)")
print(f"   deflection: {ang.mean():.5f} +- {ang.std()/np.sqrt(len(ang)):.5f} rad;  4a/b (finite path) = {exp_defl:.5f};  ratio {ang.mean()/exp_defl:.4f}")
print(f"   delay (updates - cells travelled), minus the same for a no-mass run ({tf0.mean():.2f}): {tf.mean() - tf0.mean():.2f} +- {np.hypot(tf.std()/np.sqrt(len(tf)), tf0.std()/np.sqrt(len(tf0))):.2f} updates;  2a ln(...) = {exp_dly:.2f};  ratio {(tf.mean() - tf0.mean())/exp_dly:.4f}")
ang1, tf1 = lattice_photons(a_, b, X, N=1500, weight=1.0)
print(f"   control, nudge without the (1 + v^2/c^2) weight: deflection ratio {ang1.mean()/exp_defl:.4f}  (half: the Newtonian value)")
ang2, tf2 = lattice_photons(a_, b, X, N=1500, hop_both=False)
print(f"   control, hop funded by own cell only: delay ratio {(tf2.mean() - tf0.mean())/exp_dly:.4f}  (half: gamma = 0 in the delay)")

# ---------- perihelion advance, continuum, inclined orbit
def advance(F, dF, rp=3000.0, e=0.3, norb=6):
    def rhs(t, y):
        x, P = y[:3], y[3:]; r = np.linalg.norm(x); f = F(r); E = np.sqrt(1 + f*f*(P@P)); u2 = f*f*(P@P)/E**2
        return np.concatenate([f**3*P/E, -E*(1 + u2)*dF(r)*x/r])
    v = np.sqrt(a*(1 + e)/rp); T = 2*np.pi*np.sqrt((rp/(1 - e))**3/a)
    R = np.array([[1, 0, 0], [0, np.cos(0.6), -np.sin(0.6)], [0, np.sin(0.6), np.cos(0.6)]])@np.array([[np.cos(0.4), -np.sin(0.4), 0], [np.sin(0.4), np.cos(0.4), 0], [0, 0, 1]])
    x0 = R@np.array([rp, 0, 0]); u0 = R@np.array([0, v, 0]); f0 = F(rp)
    # canonical momentum from coordinate velocity: dx/dt = f^3 P / E
    Pm = u0/f0**3; Pm = Pm/np.sqrt(1 - (u0@u0)/f0**4)                                # E = 1/sqrt(1 - u_loc^2), u_loc = v/f^2
    ev = lambda t, y: y[:3]@y[3:]
    ev.direction = 1
    s = solve_ivp(rhs, [0, (norb + 0.4)*T*1.05], np.concatenate([x0, Pm]), events=ev, rtol=1e-12, atol=1e-12, method='DOP853')
    te = s.t_events[0]; ye = s.y_events[0][te > 0.2*T][:, :3]@R                       # back to the orbital plane
    ang = np.unwrap(np.arctan2(ye[:, 1], ye[:, 0])); rr = np.linalg.norm(s.y[:3], axis=0); p = 2*rr.min()*rr.max()/(rr.min() + rr.max())
    return (ang[-1] - ang[0])/(len(ang) - 1) + (ang[0] if False else 0), 6*np.pi*a/p, np.abs(ye[:, 2]).max()
print("\n4. perihelion advance per orbit / (6 pi a / p), test body, inclined 3D orbit (r_p = 3000 a, e = 0.3)")
for lab, F, dF in (("f = exp(-a/r)  (tally read exponentially)", lambda r: np.exp(-a/r), lambda r: np.exp(-a/r)*a/r**2),
                   ("f = 1 - a/r    (level read linearly)     ", lambda r: 1 - a/r, lambda r: a/r**2)):
    adv, gr, zz = advance(F, dF)
    print(f"   {lab}: {adv/gr:.4f}    (out-of-plane drift {zz:.1e})")
print("   PPN: (2 + 2 gamma - beta)/3 -> beta = 1 (exp), beta = 1/2 (linear).  Bound: beta - 1 = (-2.7 +- 3.9)e-5 (MESSENGER, Park et al. 2017; recalled)")
