"""Copied unchanged from ../checks4/p1b_nbody.py (Lagrangian, momenta, forces, integrator, periastron
helpers) so that importing does not rerun its tests.  Do not edit; the original stays the reference."""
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

