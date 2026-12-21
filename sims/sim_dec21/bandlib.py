"""Band theory of one walker and the exact bound-state condition for two walkers with a local bond (item F1, also used by F2).

Provenance: the tick definitions and the T-matrix idea are those of the critique scratch ../sim_dec21_critique
(pairlib.py, tmat.py, t12_pos.py), re-written here so that the bond can be ANY set of two-walker vectors phi_j(k1, k2), not only the
contact (ab, ba).  Nothing is imported from that folder.

One walker.  Components (a, b) = (right mover, left mover).  A tick is a list of 2x2 factors, first applied first:
  'c1'    G, C, Sx, C, Sx, C, C      G = Ri La+ Rr La- Ri La- Rr La+ (bond-swap gadget of sim_dec20_C, rho; none if rho = 0)
          C = exp(-i th sigma_x), Sx = diag(e^{-ik}, e^{ik}), La+- = diag(e^{-+ik}, 1), R = exp(-i rho sigma_x) ('wilson') or
          exp(-i rho sigma_y) ('twisted').  Rest energy 4 th, c = 2 cells per tick.
  'comp'  C', S                      sim_composite: C' = exp(+i th sigma_x), S = Sx.  Rest energy th, c = 1; second Dirac point at k = pi.
Every tick here has det = 1, so U(k) = cos E - i sin E n.sigma with E in (0, pi); band projectors (1 +- n.sigma)/2.

Two walkers.  Momenta k1 = K/2 + p, k2 = K/2 - p; internal index 2 i1 + i2 (aa, ab, ba, bb).  The bond B = 1 + (e^{i Phi} - 1) P is
applied after the first `pos` factors of the tick; P projects on the span of the bond vectors.  With A = (free tick, cyclically started
after the bond), a state B A psi = e^{-iE} psi exists iff  det[cot(Phi/2) - Gam(E)] = 0,
   Gam_ij(E) = (1/2pi) Int dp  sum_{s1, s2 = +-}  cot((s1 E1(k1) + s2 E1(k2) - E)/2)  <phi_i| Pi_s1(k1) (x) Pi_s2(k2) |phi_j>,
which is <phi_i| -i (A + lam)(A - lam)^-1 |phi_j>, lam = e^{-iE}, written in the band basis."""
import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
I2 = np.eye(2, dtype=complex)
CHI_S = np.array([0, 1, 1, 0], complex)/math.sqrt(2)      # (ab + ba)/sqrt2
CHI_A = np.array([0, 1, -1, 0], complex)/math.sqrt(2)     # (ab - ba)/sqrt2


def rot(ax, ang):
    """exp(-i ang sigma_ax), ax = 'x' (coin axis; the 'wilson' gadget) or 'y' (the 'twisted' gadget)"""
    c, s = math.cos(ang), math.sin(ang)
    return (c*I2 - 1j*s*SX) if ax == 'x' else (c*I2 - 1j*s*SY)


class Tick:
    def __init__(self, name='c1', kind='wilson', rho=0.3, pos=None):
        self.name, self.kind, self.rho = name, kind, rho
        if name == 'c1':
            self.E0_over_th, self.c, self.centres = 4.0, 2.0, (0.0,)
            self.nfac = 14 if rho != 0.0 else 6
            self.pos = (9 if rho != 0.0 else 1) if pos is None else pos      # c1_pair's placement: after G and one C
        elif name == 'comp':
            self.E0_over_th, self.c, self.centres = 1.0, 1.0, (0.0, math.pi)
            self.nfac = 2
            self.pos = 1 if pos is None else pos                              # sim_composite: after the coin, before the hop
        else:
            raise ValueError(name)

    def labels(self):
        if self.name == 'comp':
            return ['C', 'S']
        g = ['Ri', 'La+', 'Rr', 'La-', 'Ri', 'La-', 'Rr', 'La+'] if self.rho != 0.0 else []
        return g + ['C', 'Sx', 'C', 'Sx', 'C', 'C']

    def factors(self, k, th):
        k = np.asarray(k, float)
        n = k.shape[0]
        one = np.ones(n)

        def D(a, b):
            m = np.zeros((n, 2, 2), complex)
            m[:, 0, 0], m[:, 1, 1] = a, b
            return m
        cst = lambda M: np.broadcast_to(M, (n, 2, 2))
        Sx = D(np.exp(-1j*k), np.exp(1j*k))
        if self.name == 'comp':
            return [cst(rot('x', -th)), Sx]
        C = cst(rot('x', th))
        g = []
        if self.rho != 0.0:
            ax = 'x' if self.kind == 'wilson' else 'y'
            Rr, Ri = cst(rot(ax, -self.rho)), cst(rot(ax, self.rho))
            mv = lambda d: D(np.exp(-1j*k*d), one)
            g = [Ri, mv(1), Rr, mv(-1), Ri, mv(-1), Rr, mv(1)]
        return g + [C, Sx, C, Sx, C, C]

    def U(self, k, th, pos=None):
        """the tick started after the bond (cyclic order): factors pos.., then factors ..pos-1"""
        pos = self.pos if pos is None else pos
        f = self.factors(k, th)
        out = np.broadcast_to(I2, (len(f[0]), 2, 2))
        for i in list(range(pos, len(f))) + list(range(pos)):
            out = f[i] @ out
        return out


def decomp(U):
    """U = cos E - i sin E n.sigma  ->  E in (0, pi), n.sigma as (n, 2, 2), and |det U - 1|"""
    u0 = 0.5*(U[:, 0, 0] + U[:, 1, 1])
    dev = float(np.abs(U[:, 0, 0]*U[:, 1, 1] - U[:, 0, 1]*U[:, 1, 0] - 1).max()) + float(np.abs(u0.imag).max())
    M = 1j*(U - u0[:, None, None]*I2)                     # = sin E n.sigma
    s = np.sqrt(np.abs(M[:, 0, 0]*M[:, 1, 1] - M[:, 0, 1]*M[:, 1, 0]))     # det(n.sigma sin E) = -sin^2 E
    E = np.arctan2(s, u0.real)
    return E, M/s[:, None, None], dev


def E1(tick, k, th):
    k = np.atleast_1d(np.asarray(k, float))
    return decomp(tick.U(k, th))[0]


def one_walker(tick, th):
    """E0, E'(0), E0 E''(0) (as 'c2'), dlnE0/dln th at k = 0.  The curvature is taken from E^2, which is almost exactly quadratic in k,
    with a 5-point stencil of step 0.1 E0/c: E itself is only known to 1e-16/E0 (relative), so small steps lose the curvature to roundoff."""
    E0h = tick.E0_over_th*max(th, 1e-12)
    h = 0.1*E0h/tick.c
    e = E1(tick, np.array([-2*h, -h, 0.0, h, 2*h]), th)
    q = e*e
    d1 = (8*(q[3] - q[1]) - (q[4] - q[0]))/(12*h)/(2*e[2])
    EEpp = 0.5*(-q[4] + 16*q[3] - 30*q[2] + 16*q[1] - q[0])/(12*h*h) - d1*d1
    d = 0.02
    t = [float(E1(tick, 0.0, th*math.exp(s*d))[0]) for s in (-2, -1, 1, 2)]
    w1 = (8*(t[2] - t[1]) - (t[3] - t[0]))/(12*d)/e[2]
    return dict(E0=float(e[2]), E1p=float(d1), E1pp=float(EEpp/e[2]), w1=float(w1), c2=float(EEpp))


# ---------------------------------------------------------------------------------------------- quadrature over the relative momentum
_GL = {}


def nodes(kap, centres=(0.0,), N=6000):
    """Gauss-Legendre in u with p = centre + kap sinh(u) on each arc of the zone; weights sum to 2 pi"""
    half = math.pi/len(centres)
    n = N//len(centres)
    if n not in _GL:
        _GL[n] = roots_legendre(n)
    x, w = _GL[n]
    um = math.asinh(half/kap)
    p0, w0 = kap*np.sinh(um*x), um*w*kap*np.cosh(um*x)
    return np.concatenate([c + p0 for c in centres]), np.concatenate([w0]*len(centres))


def grid(Np=2048):
    """uniform midpoint grid on the zone (never hits p = 0)"""
    return -math.pi + 2*math.pi*(np.arange(Np) + 0.5)/Np


def op1(NS, phi):
    """(NS (x) 1) phi,  phi (n, 4, m)"""
    n, _f, m = phi.shape
    return np.einsum('nab,nbcm->nacm', NS, phi.reshape(n, 2, 2, m)).reshape(n, 4, m)


def op2(NS, phi):
    n, _f, m = phi.shape
    return np.einsum('ncd,nadm->nacm', NS, phi.reshape(n, 2, 2, m)).reshape(n, 4, m)


def quad_forms(NS1, NS2, phi):
    """Q[(s1, s2)] = phi^+ Pi_s1 (x) Pi_s2 phi as (n, m, m)"""
    a, b = op1(NS1, phi), op2(NS2, phi)
    ab = op1(NS1, b)
    pc = phi.conj()
    q0, q1, q2, q12 = (np.einsum('nci,ncj->nij', pc, x) for x in (phi, a, b, ab))
    return {(s1, s2): 0.25*(q0 + s1*q1 + s2*q2 + s1*s2*q12) for s1 in (1, -1) for s2 in (1, -1)}


# ---------------------------------------------------------------------------------------------- bond vectors
class Bond:
    """kind: 'contact' (ab, ba), 'contact_s' (ab + ba), 'S' (fixed coefficients c[r, comp], |r| <= n: the same-sign contact built at th = 0),
    'Sth' (the same construction at the current coin angle, full range), 'pos' (ab + ba projected on the positive band of both walkers)"""
    def __init__(self, kind, coeff=None, rs=None):
        self.kind, self.coeff, self.rs = kind, coeff, rs

    def vectors(self, tick, th, K, p, wts):
        n = len(p)
        if self.kind == 'contact':
            v = np.zeros((n, 4, 2), complex)
            v[:, 1, 0] = v[:, 2, 1] = 1.0
            return v
        if self.kind == 'contact_s':
            return np.broadcast_to(CHI_S[None, :, None], (n, 4, 1)).copy()
        if self.kind == 'S':
            lift = np.where(self.rs % 2 == 0, 1.0, math.cos(K/2))               # odd r: the two placements of the centre, averaged
            ph = np.exp(-1j*np.outer(p, self.rs))*lift[None, :]
            v = ph @ self.coeff                                                 # (n, 4)
            nrm = math.sqrt(float((np.abs(self.coeff)**2*lift[:, None]**2).sum()))
            return (v/nrm)[:, :, None]
        NS1 = decomp(tick.U(K/2 + p, th))[1]
        NS2 = decomp(tick.U(K/2 - p, th))[1]
        chi = np.broadcast_to(CHI_S[None, :, None], (n, 4, 1))
        if self.kind == 'Sth':
            v = 0.5*(chi + op1(NS1, op2(NS2, chi)))
        elif self.kind == 'pos':
            v = 0.25*(chi + op1(NS1, chi) + op2(NS2, chi) + op1(NS1, op2(NS2, chi)))
        else:
            raise ValueError(self.kind)
        nrm = math.sqrt(float((wts*(np.abs(v[:, :, 0])**2).sum(1)).sum()/(2*math.pi)))
        return v/nrm


def same_sign_projection(tick, th, chi=CHI_S, Np=2048):
    """coefficients c[r] (4-vectors) of Pi_same(p) chi = sum_r c_r e^{-ipr} at K = 0, r = -Np/2 .. Np/2 - 1; and the grid"""
    p = grid(Np)
    NS1, NS2 = decomp(tick.U(p, th))[1], decomp(tick.U(-p, th))[1]
    c0 = np.broadcast_to(chi[None, :, None], (Np, 4, 1))
    v = 0.5*(c0 + op1(NS1, op2(NS2, c0)))[:, :, 0]
    rs = np.arange(-Np//2, Np//2)
    c = (np.exp(1j*np.outer(rs, p)) @ v)/Np
    return rs, c


def S_bond(tick, n, th=0.0, chi=CHI_S, Np=2048):
    """the same-sign contact cut to |r| <= n and normalised (built at coin angle th, default 0)"""
    rs, c = same_sign_projection(tick, th, chi, Np)
    keep = np.abs(rs) <= n
    c = c[keep]
    return Bond('S', c/np.linalg.norm(c), rs[keep])


def mixed_weight(tick, th, bond, Np=4096, K=0.0):
    """weight matrix of the bond vectors on pairs with one walker in each band (uniform grid; exact for smooth integrands)"""
    p = grid(Np)
    w = np.full(Np, 2*math.pi/Np)
    v = bond.vectors(tick, th, K, p, w)
    Q = quad_forms(decomp(tick.U(K/2 + p, th))[1], decomp(tick.U(K/2 - p, th))[1], v)
    return (Q[(1, -1)] + Q[(-1, 1)]).mean(0)


def mixed_matrix_window(tick, th, n, Np=2048):
    """Hermitian matrix of the mixed-sign weight on all local vectors with |r| <= n (index (r, comp)), K = 0"""
    p = grid(Np)
    NS1, NS2 = decomp(tick.U(p, th))[1], decomp(tick.U(-p, th))[1]
    NN = np.einsum('nab,ncd->nacbd', NS1, NS2).reshape(Np, 4, 4)
    Pm = 0.5*(np.eye(4)[None] - NN)
    d = np.arange(-2*n, 2*n + 1)
    Md = np.einsum('dn,nij->dij', np.exp(1j*np.outer(d, p)), Pm)/Np          # M_d = mean_p Pm(p) e^{ipd}
    size = 2*n + 1
    W = np.zeros((size, 4, size, 4), complex)
    for i in range(size):
        for j in range(size):
            W[i, :, j, :] = Md[(i - j) + 2*n]
    W = W.reshape(4*size, 4*size)
    return 0.5*(W + W.conj().T)


# ---------------------------------------------------------------------------------------------- bound state
class Pair:
    def __init__(self, tick, bond, N=4000):
        self.tick, self.bond, self.N = tick, bond, N

    def thr(self, th, K=0.0):
        """reference energy 2 E1(K/2) (the two-walker threshold when the band is even)"""
        return 2*float(E1(self.tick, K/2, th)[0])

    def kap(self, th, beta):
        return max(1e-12, 0.5*self.tick.E0_over_th*th*math.sqrt(2*beta)/self.tick.c)

    def Gam(self, E, th, K=0.0, kap=None, beta_hint=1e-3):
        t = self.tick
        kap = kap or self.kap(th, beta_hint)
        p, w = nodes(kap, t.centres, self.N)
        Ea, NS1, _ = decomp(t.U(K/2 + p, th))
        Eb, NS2, _ = decomp(t.U(K/2 - p, th))
        v = self.bond.vectors(t, th, K, p, w)
        Q = quad_forms(NS1, NS2, v)
        g = 0
        for (s1, s2), q in Q.items():
            g = g + np.einsum('n,nij->ij', w/np.tan(0.5*(s1*Ea + s2*Eb - E)), q)
        g = g/(2*math.pi)
        return 0.5*(g + g.conj().T), float(np.abs(g - g.conj().T).max())

    def g(self, beta, th, K=0.0, kap=None, which=-1):
        """top eigenvalue of Gam at E = thr(K) (1 - beta)"""
        G, _ = self.Gam(self.thr(th, K)*(1 - beta), th, K, kap or self.kap(th, beta), beta)
        return float(np.linalg.eigvalsh(G)[which])

    def phi_of_beta(self, beta, th):
        return 2*math.atan2(1.0, self.g(beta, th))

    def beta_of_phi(self, Phi, th, K=0.0, guess=None, kap=None):
        c = 1/math.tan(Phi/2)
        if guess is None:
            xs = np.linspace(-9, -0.3, 59)
            v = [self.g(10.0**x, th, K) - c for x in xs]
            for i in range(len(xs) - 1):
                if v[i]*v[i + 1] < 0 and abs(v[i]) < 1e6 and abs(v[i + 1]) < 1e6:
                    guess = 10.0**brentq(lambda x: self.g(10.0**x, th, K) - c, xs[i], xs[i + 1], xtol=1e-12)
                    break
            if guess is None:
                return None
            kap = self.kap(th, guess)
        kap = kap or self.kap(th, guess)
        f = lambda x: self.g(guess*math.exp(x), th, K, kap) - c
        a, b = -0.02, 0.02
        while f(a)*f(b) > 0:
            a, b = 2*a, 2*b
            if b > 3:
                return None
        return guess*math.exp(brentq(f, a, b, xtol=1e-15, rtol=8.9e-16))

    def row(self, th, beta=None, Phi=None):
        """all free-fall quantities at coin angle th on a line of fixed beta (Phi solved) or fixed Phi (beta solved)"""
        ow = one_walker(self.tick, th)
        if beta is None:
            beta = self.beta_of_phi(Phi, th)
            if beta is None:
                return None
        kap = self.kap(th, beta)
        g0 = self.g(beta, th, 0.0, kap)
        Phi = 2*math.atan2(1.0, g0)
        herm = self.Gam(self.thr(th)*(1 - beta), th, 0.0, kap, beta)[1]
        d = 0.02                                                      # implicit derivative d beta / d ln th at fixed Phi (5-point stencils)
        gt = [self.g(beta, th*math.exp(s*d), 0.0, kap*math.exp(s*d)) for s in (-2, -1, 1, 2)]
        gb = [self.g(beta*math.exp(s*d), th, 0.0, kap) for s in (-2, -1, 1, 2)]
        g_lnth = (8*(gt[2] - gt[1]) - (gt[3] - gt[0]))/(12*d)
        g_lnb = (8*(gb[2] - gb[1]) - (gb[3] - gb[0]))/(12*d)
        dlnb = -g_lnth/g_lnb                                          # d ln beta / d ln th at fixed Phi
        Wr = 1 - beta*dlnb/((1 - beta)*ow['w1'])                      # (dlnE_b/dln th) / w1
        h = 0.2*self.tick.E0_over_th*th/self.tick.c                   # E_b(K) at five K (fixed Phi); step c h / E_b = 0.1, curvature from E_b^2
        e = {0: self.thr(th)*(1 - beta)}
        for s in (-2, -1, 1, 2):
            bK = self.beta_of_phi(Phi, th, s*h, guess=beta, kap=kap)
            e[s] = self.thr(th, s*h)*(1 - bK)
        v_odd = (8*(e[1] - e[-1]) - (e[2] - e[-2]))/(12*h)
        EEpp = 0.5*(-e[2]**2 + 16*e[1]**2 - 30*e[0]**2 + 16*e[-1]**2 - e[-2]**2)/(12*h*h) - v_odd*v_odd
        Ir = EEpp/ow['c2']
        R = Wr*Ir
        return dict(th=th, beta=beta, Phi=Phi, herm=herm, dlnb=dlnb, W_ratio=Wr, I_ratio=Ir, R=R, v_odd=v_odd, v1_odd=ow['E1p'],
                    dW=(Wr - 1)/beta, dI=(Ir - 1)/beta, dR=(R - 1)/beta, w1=ow['w1'], c2=ow['c2'])


def Z_bond(tick, n, th=0.0, chi=CHI_S, tol=1e-10, Np=2048):
    """the contact vector chi at r = 0 projected on the NULL SPACE of the mixed-sign weight matrix of the window |r| <= n (built at coin
    angle th, default 0), normalised.  Returns (bond, info); bond is None if the window has no null vector."""
    M = mixed_matrix_window(tick, th, n, Np)
    w, v = np.linalg.eigh(M)
    null = v[:, w < tol]
    x = np.zeros(4*(2*n + 1), complex)
    x[4*n:4*n + 4] = chi
    info = dict(n=n, min_eig=float(w[0]), null_dim=int(null.shape[1]))
    if null.shape[1] == 0:
        return None, info
    c = null @ (null.conj().T @ x)
    info['overlap_with_contact'] = float(np.linalg.norm(c)**2)
    c = (c/np.linalg.norm(c)).reshape(2*n + 1, 4)
    return Bond('S', c, np.arange(-n, n + 1)), info
