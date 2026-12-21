# Part 1b.  Numerical tests with the model's own many-body Lagrangian (G = c = 1).
#
# Eliminating the scalar T potential (flat-space wave equation, variational sink E(1+v^2) f, clock f = exp(phi),
# both-funded hop) between point masses gives, to first post-Newtonian order,
#   L = sum m_a (v_a^2/2 + v_a^4/8)
#     + sum_{a<b} (m_a m_b / r_ab) [ 1 + (3/2)(v_a^2 + v_b^2) + C v_a.v_b - (1/2)(v_a.n)(v_b.n) ]
#     - (1/2) sum_a m_a ( sum_{b!=a} m_b / r_ab )^2
# with C = +1/2 for the model (the +1/2 is the retardation of the scalar potential) and C = -7/2 for GR (Einstein-
# Infeld-Hoffmann).  Velocities are relative to the substrate.  The only difference is 4 m_a m_b v_a.v_b / r: the
# gravitomagnetic term.  "Model + vector tally" (T current also sourced by 4 x momentum) is C = -7/2, i.e. GR.
# Equations of motion: exact Euler-Lagrange equations of this L, integrated in (x, p) with v solved from p.
import numpy as np, sys
from scipy.integrate import solve_ivp
RUN = sys.argv[1] if len(sys.argv) > 1 else 'T1T2T3T4'
from scipy.optimize import brentq

def lagr(x, v, m, C):
    L = np.sum(m*(0.5*(v*v).sum(1) + 0.125*(v*v).sum(1)**2)); n = len(m); Phi = np.zeros(n)
    for a in range(n):
        for b in range(n):
            if a == b: continue
            d = x[a] - x[b]; r = np.linalg.norm(d); nn = d/r; Phi[a] += m[b]/r
            if a < b:
                L += m[a]*m[b]/r*(1 + 1.5*(v[a]@v[a] + v[b]@v[b]) + C*(v[a]@v[b]) - 0.5*(v[a]@nn)*(v[b]@nn))
    return L - 0.5*np.sum(m*Phi**2)

def mom_force(x, v, m, C, dyn=None):
    """p_a = dL/dv_a and F_a = dL/dx_a for all bodies (vectorised over pairs)."""
    d = x[:, None, :] - x[None, :, :]; r = np.sqrt((d*d).sum(-1)); np.fill_diagonal(r, 1.0)
    nn = d/r[..., None]; mm = m[:, None]*m[None, :]; np.fill_diagonal(mm, 0.0)
    v2 = (v*v).sum(1); vv = v@v.T
    van = np.einsum('ai,abi->ab', v, nn); vbn = np.einsum('bi,abi->ab', v, nn)       # v_a.n_ab, v_b.n_ab
    Phi = (m[None, :]/r*(1 - np.eye(len(m)))).sum(1)
    w = mm/r
    p = m[:, None]*v*(1 + 0.5*v2)[:, None] + 3*w.sum(1)[:, None]*v + C*(w@v) - 0.5*np.einsum('ab,abi,ab->ai', w, nn, vbn)
    A = 1 + 1.5*(v2[:, None] + v2[None, :]) + C*vv
    w2 = mm/r**2
    F = -np.einsum('ab,ab,abi->ai', w2, A, nn) \
        - 0.5*(np.einsum('ab,ab->a', w2, vbn)[:, None]*v + (w2*van)@v - 3*np.einsum('ab,ab,ab,abi->ai', w2, van, vbn, nn)) \
        + np.einsum('ab,ab,abi->ai', w2, Phi[:, None] + Phi[None, :], nn)
    return p, F

def v_from_p(x, p, m, C, v0=None):
    v = p/m[:, None] if v0 is None else v0.copy()
    for _ in range(60):
        pp, _ = mom_force(x, v, m, C)
        dv = (p - pp)/m[:, None]; v += dv
        if np.abs(dv).max() < 1e-16*max(1.0, np.abs(v).max()) + 1e-18: break
    return v

class Sys:
    def __init__(self, m, C): self.m = np.asarray(m, float); self.C = C; self.n = len(m); self.vlast = None
    def rhs(self, t, y):
        x = y[:3*self.n].reshape(-1, 3); p = y[3*self.n:].reshape(-1, 3)
        v = v_from_p(x, p, self.m, self.C, self.vlast); self.vlast = v
        _, F = mom_force(x, v, self.m, self.C)
        return np.concatenate([v.ravel(), F.ravel()])
    def y0(self, x, v):
        p, _ = mom_force(np.asarray(x, float), np.asarray(v, float), self.m, self.C); self.vlast = None
        return np.concatenate([np.ravel(x), p.ravel()])
    def run(self, x, v, T, **kw):
        return solve_ivp(self.rhs, [0, T], self.y0(x, v), method='DOP853', rtol=1e-12, atol=1e-15, dense_output=True, **kw)
    def vel(self, y):
        x = y[:3*self.n].reshape(-1, 3); p = y[3*self.n:].reshape(-1, 3); return v_from_p(x, p, self.m, self.C)

# ---------------------------------------------------------------- unit test: p and F against finite differences of L
rng = np.random.default_rng(0)
m = np.array([1.0, 0.3, 0.02, 0.5]); x = rng.normal(size=(4, 3))*10; v = rng.normal(size=(4, 3))*0.1
for C in (0.5, -3.5):
    p, F = mom_force(x, v, m, C); err = 0
    for a in range(4):
        for i in range(3):
            h = 1e-5; xp = x.copy(); xm = x.copy(); xp[a, i] += h; xm[a, i] -= h
            err = max(err, abs((lagr(xp, v, m, C) - lagr(xm, v, m, C))/(2*h) - F[a, i]))
            vp = v.copy(); vm = v.copy(); vp[a, i] += h; vm[a, i] -= h
            err = max(err, abs((lagr(x, vp, m, C) - lagr(x, vm, m, C))/(2*h) - p[a, i]))
    print(f"unit test, C = {C:+.1f}: max |finite-difference dL/dx, dL/dv - coded F, p| = {err:.1e}")

# ---------------------------------------------------------------- helpers: periastron passages of a two-body orbit
def periastra(S, sol, ia=0, ib=1, T=None):
    """times, directions and separations at the minima of |x_a - x_b|"""
    def rdot(t):
        y = sol.sol(t); x = y[:3*S.n].reshape(-1, 3); v = S.vel(y); d = x[ia] - x[ib]; return d@(v[ia] - v[ib])
    ts = np.linspace(0, sol.t[-1], 4000); f = np.array([rdot(t) for t in ts]); out = []
    for k in range(len(ts) - 1):
        if f[k] < 0 <= f[k+1]:
            t0 = brentq(rdot, ts[k], ts[k+1], xtol=1e-13, rtol=1e-14); y = sol.sol(t0); x = y[:3*S.n].reshape(-1, 3); out.append((t0, x[ib] - x[ia]))
    return out
def two_body_ic(m1, m2, a, e, w=np.zeros(3), plane='xy'):
    M = m1 + m2; rp = a*(1 - e); vp = np.sqrt(M*(1 + e)/rp)
    d = np.array([rp, 0, 0.]); u = np.array([0, vp, 0.])
    x = np.array([-m2/M*d, m1/M*d]); v = np.array([-m2/M*u, m1/M*u]) + w
    return x, v
def advance_per_orbit(m1, m2, a, e, C, w=np.zeros(3), norb=12):
    S = Sys([m1, m2], C); x, v = two_body_ic(m1, m2, a, e, w); P = 2*np.pi*np.sqrt(a**3/(m1 + m2))
    sol = S.run(x, v, (norb + 0.5)*P); pe = periastra(S, sol)
    ang = np.unwrap([np.arctan2(d[1], d[0]) for _, d in pe]); rp = np.array([np.linalg.norm(d) for _, d in pe])
    zz = np.array([d[2] for _, d in pe])
    return (ang[-1] - ang[0])/(len(ang) - 1), (rp[-1] - rp[0])/(len(rp) - 1), (zz[-1] - zz[0])/(len(zz) - 1)

if "T1" in RUN:
  print("\nT1. periastron advance per orbit / (6 pi M / p), system at rest in the substrate   (a = 2000, e = 0.4)")
  a, e = 2000.0, 0.4; p_ = a*(1 - e*e)
  print("     mass ratio      model (C=+1/2)   GR (C=-7/2)    PPN formula with alpha1 = -8:  1 - (8/3) m1 m2/M^2")
  for m1, m2 in ((1.0, 1e-7), (1.0, 0.25), (1.0, 1.0)):
      M = m1 + m2; gr = 6*np.pi*M/p_; nu = m1*m2/M**2
      am, _, _ = advance_per_orbit(m1, m2, a, e, 0.5); ag, _, _ = advance_per_orbit(m1, m2, a, e, -3.5)
      print(f"     {m2/m1:8.1e}       {am/gr:8.4f}        {ag/gr:8.4f}        {1 - 8*nu/3:8.4f}")

# ---------------------------------------------------------------- T2: the whole system moves through the substrate
def gauss_pf(a, e, w, GM=1.0, coef=4.0, n=20000):
    """first-order secular change per orbit of the periastron angle and of e, for the extra acceleration
       a_PF = coef [ (w.v) grad U - w (v.grad U) ]   (orbit in the xy plane, periastron on +x)"""
    f = np.linspace(0, 2*np.pi, n, endpoint=False); p = a*(1 - e*e); r = p/(1 + e*np.cos(f)); h = np.sqrt(GM*p)
    er = np.stack([np.cos(f), np.sin(f), 0*f], 1); et = np.stack([-np.sin(f), np.cos(f), 0*f], 1)
    vr = GM/h*e*np.sin(f); vt = h/r; v = vr[:, None]*er + vt[:, None]*et
    gU = -GM/r[:, None]**2*er
    acc = coef*((v@w)[:, None]*gU - w[None, :]*(v*gU).sum(1)[:, None])
    R = (acc*er).sum(1); Tt = (acc*et).sum(1)
    dt_df = r*r/h
    dom = (np.sqrt(1 - e*e)/(np.sqrt(GM/a**3)*a*e)*(-R*np.cos(f) + Tt*(1 + r/p)*np.sin(f))*dt_df).mean()*2*np.pi
    de = (np.sqrt(1 - e*e)/(np.sqrt(GM/a**3)*a)*(R*np.sin(f) + Tt*(np.cos(f) + (e + np.cos(f))/(1 + e*np.cos(f))))*dt_df).mean()*2*np.pi
    return dom, de
if "T2" in RUN:
  print("\nT2. Sun + Mercury-like pair (m2/m1 = 1e-7, a = 2000, e = 0.4) moving at w through the substrate: periastron advance per orbit / GR value")
  print("     w (direction)                    model      GR control   model - control   predicted from alpha1 = -8 (a_PF = 4[(w.v)grad U - w(v.grad U)])")
  gr = 6*np.pi/p_
  for lab, w in (("0", np.zeros(3)), ("0.003 along periastron (x)", np.array([0.003, 0, 0])), ("0.003 across (y)", np.array([0, 0.003, 0])),
                 ("0.006 across (y)", np.array([0, 0.006, 0])), ("0.003 out of plane (z)", np.array([0, 0, 0.003]))):
      am, _, _ = advance_per_orbit(1.0, 1e-7, a, e, 0.5, w); ag, _, _ = advance_per_orbit(1.0, 1e-7, a, e, -3.5, w)
      dom, de = gauss_pf(a, e, w)
      print(f"     {lab:30s} {am/gr:9.4f}   {ag/gr:9.4f}     {(am-ag)/gr:9.4f}        {dom/gr:9.4f}")
  # real Mercury, first-order secular rates from the same quadrature
  c = 299792.458; AU = 1.495978707e8; GMs = 1.32712440018e11          # km, km^3/s^2
  aM, eM, iM, OmM, omM = 0.387098*AU, 0.205630, np.radians(7.005), np.radians(48.331), np.radians(29.124)   # J2000 elements (from memory)
  lam, bet, wmag = np.radians(171.67), np.radians(-11.13), 369.82      # Sun's velocity w.r.t. the CMB frame, ecliptic coordinates (from memory)
  wecl = wmag*np.array([np.cos(bet)*np.cos(lam), np.cos(bet)*np.sin(lam), np.sin(bet)])
  Rz = lambda t: np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]); Rx = lambda t: np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
  Rot = Rz(OmM)@Rx(iM)@Rz(omM); worb = Rot.T@wecl                      # components along periastron, across, normal
  aa = aM/(GMs/c**2); dom, de = gauss_pf(aa, eM, worb/c)               # units GM = c = 1
  Pyr = 87.969/365.25; grM = 6*np.pi/(aa*(1 - eM**2))
  tosec = np.degrees(1)*3600/Pyr*100
  print(f"\n     Mercury, substrate frame = CMB frame (Sun moves at {wmag:.0f} km/s; in-plane components {worb[0]:.0f}, {worb[1]:.0f}, normal {worb[2]:.0f} km/s):")
  print(f"        GR advance {grM*tosec:.2f} arcsec/century;  extra advance from alpha1 = -8: {dom*tosec:+.1f} arcsec/century ({dom/grM:+.1f} x GR);  de/dt = {de/Pyr*100:+.2e} per century")
  print(f"        (bound used in the report: |alpha1| < 4e-5, binary pulsar PSR J1738+0333, Shao & Wex 2012)")

# ---------------------------------------------------------------- T3: Nordtvedt effect, tight binary falling toward a distant mass
def nordtvedt(C, mb, d, plane, D=1000.0, Mbig=1.0, T=1500.0, single=False):
    """binary of two masses mb, separation d, released at rest at distance D from Mbig (at rest in the substrate).
       returns the initial acceleration of the binary's centre toward Mbig, from a fit s(t) = a t^2/2 + b t^4 over the run."""
    vrel = np.sqrt(2*mb/d)
    if plane == 'containing g': e1, e2 = np.array([1., 0, 0]), np.array([0, 1., 0])
    else:                       e1, e2 = np.array([0, 1., 0]), np.array([0, 0, 1.])
    if single: m = [Mbig, 2*mb]; x = np.array([[0, 0, 0.], [D, 0, 0]]); v = np.zeros((2, 3))
    else:
        m = [Mbig, mb, mb]; x = np.array([[0, 0, 0.], D*np.array([1., 0, 0]) + d/2*e1, D*np.array([1., 0, 0]) - d/2*e1])
        v = np.array([[0, 0, 0.], vrel/2*e2, -vrel/2*e2])
    S = Sys(m, C); sol = S.run(x, v, T)
    ts = np.linspace(0, T, 6001); xs = np.array([sol.sol(t)[:3*S.n].reshape(-1, 3) for t in ts])
    s_ = D - (xs[:, 1:, 0].mean(1) - xs[:, 0, 0])
    A = np.stack([0.5*ts**2, ts**4], 1); co = np.linalg.lstsq(A, s_, rcond=None)[0]
    return co[0]
if "T3" in RUN:
  print("\nT3. Nordtvedt test: equal-mass circular binary (self-gravity |Omega|/M c^2 = m/2d) released at rest 1000 units from a unit mass")
  print("     m/2d        plane of binary     accel(model)/accel(GR) - 1     eta = -(that)/(m/2d)     GR: binary / single body - 1")
  for mb, d, plane in ((1e-3, 0.25, 'containing g'), (1e-3, 0.25, 'normal to g'), (1e-3, 0.5, 'containing g'), (5e-4, 0.5, 'containing g')):
        fm = nordtvedt(0.5, mb, d, plane); fg = nordtvedt(-3.5, mb, d, plane); fs = nordtvedt(-3.5, mb, d, plane, single=True)
        s_ = mb/(2*d)
        print(f"     {s_:.1e}     {plane:15s}      {fm/fg - 1:+.5e}                {-(fm/fg - 1)/s_:6.3f}               {fg/fs - 1:+.2e}")
  print("     PPN formula: eta = 4 beta - gamma - 3 - alpha1 + (2/3) alpha2 = 8 for the model (0 for GR)")
  gE, gMn = 4.64e-10, 1.9e-11
  print(f"     Earth-Moon: difference of free-fall accelerations toward the Sun = eta x ({gE:.2e} - {gMn:.1e}) = {8*(gE-gMn):.1e};  lunar-orbit polarisation ~ 13.1 m x eta = {13.1*8:.0f} m  (self-energies and 13.1 m from memory)")

# ---------------------------------------------------------------- T4: frame dragging (Lense-Thirring) by a rotating ring of masses
def test_rhs(C, ms, Rr, Om):
    nb = len(ms); ph0 = 2*np.pi*np.arange(nb)/nb
    # potential of the ring masses on each other (constant for a rigid ring)
    xs0 = Rr*np.stack([np.cos(ph0), np.sin(ph0), 0*ph0], 1); dd = np.linalg.norm(xs0[:, None] - xs0[None], axis=-1); np.fill_diagonal(dd, np.inf)
    Phis = (ms[None, :]/dd).sum(1)
    def src(t):
        ph = ph0 + Om*t; xs = Rr*np.stack([np.cos(ph), np.sin(ph), 0*ph], 1); vs = Rr*Om*np.stack([-np.sin(ph), np.cos(ph), 0*ph], 1); return xs, vs
    def pF(t, x, v):
        xs, vs = src(t); d = x[None] - xs; r = np.linalg.norm(d, axis=1); n = d/r[:, None]
        vn = n@v; vbn = (vs*n).sum(1); w1 = ms/r; w2 = ms/r**2; v2 = v@v; vb2 = (vs*vs).sum(1)
        p = v*(1 + 0.5*v2) + 3*w1.sum()*v + C*(w1@vs) - 0.5*((w1*vbn)@n)
        A = 1 + 1.5*(v2 + vb2) + C*(vs@v); Phia = w1.sum()
        F = -((w2*A)@n) - 0.5*((w2*vbn).sum()*v + (w2*vn)@vs - 3*((w2*vn*vbn)@n)) + (w2*(Phia + Phis))@n
        return p, F
    return pF
def lt_run(C, norb=4, incl=np.pi/2):
    nb, Mr, Rr, vring = 16, 0.01, 1.0, 0.05; ms = np.full(nb, Mr/nb); Om = vring/Rr; pF = test_rhs(C, ms, Rr, Om)
    a = 30.0; v0 = np.sqrt(Mr/a); P = 2*np.pi*a/v0
    x0 = np.array([a, 0, 0.]); u0 = v0*np.array([0, np.cos(incl), np.sin(incl)])
    last = [u0.copy()]
    def rhs(t, y):
        x, p = y[:3], y[3:]; v = last[0].copy()
        for _ in range(60):
            pp, _ = pF(t, x, v); dv = p - pp; v += dv
            if np.abs(dv).max() < 1e-17: break
        last[0] = v; _, F = pF(t, x, v); return np.concatenate([v, F])
    p0, _ = pF(0.0, x0, u0)
    sol = solve_ivp(rhs, [0, norb*P], np.concatenate([x0, p0]), method='DOP853', rtol=1e-11, atol=1e-14, dense_output=True)
    def node(t):
        y = sol.sol(t); x, p = y[:3], y[3:]; v = last[0].copy()
        for _ in range(60):
            pp, _ = pF(t, x, v); dv = p - pp; v += dv
            if np.abs(dv).max() < 1e-17: break
        Lv = np.cross(x, v); return np.arctan2(Lv[0], -Lv[1])          # longitude of the ascending node
    ts = np.linspace(0, norb*P, 80*norb + 1); nd = np.unwrap([node(t) for t in ts])
    rate = np.polyfit(ts, nd, 1)[0]
    rr = np.array([np.linalg.norm(sol.sol(t)[:3]) for t in ts]); aa = 0.5*(rr.min() + rr.max()); ee = (rr.max() - rr.min())/(rr.max() + rr.min())
    J = Mr*Rr*vring
    return rate*P, 2*J/(aa**3*(1 - ee*ee)**1.5)*P
if "T4" in RUN:
 print("\nT4. frame dragging: test body on a polar orbit (a = 30) round a ring (mass 0.01, radius 1, rim speed 0.05c, 16 masses)")
 for lab, C in (("model (scalar T layer, C=+1/2)", 0.5), ("GR / model + vector tally (C=-7/2)", -3.5)):
    got, lt = lt_run(C)
    print(f"     {lab:36s}: node advance per orbit {got:+.3e} rad;  Lense-Thirring formula 2J/(a^3 (1-e^2)^1.5) x period = {lt:+.3e};  ratio {got/lt:+.4f}")
