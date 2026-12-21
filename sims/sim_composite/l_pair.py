"""Two-walker band machinery for Plan L (own code; the even-sublattice step is the critique scratch's rel_step, made sparse).

Single walker, per tick: coin [[cos th, i sin th], [i sin th, cos th]] on (R, L), then the hop.
  world 'coin'  th = m f, R hops +1, L hops -1.
  world 'A'     th = m f + (-1)^x chi, cos chi = f^2 (staggered coin; light speed f^2), same hop.
  world 'S'     th = m f; each mover also carries a flag (go, wait).  Per tick the flag is reflected about
                |s> = (f, sqrt(1 - f^2)):  F = 2|s><s| - 1; then 'go' hops one cell in the mover's direction, 'wait' stays.
                The mover label is never touched by the hop.  Low band of a mover: E = k/2 + arcsin((2 f^2 - 1) sin(k/2)),
                speed f^2 at k = 0, no curvature there; partner band at quasi-energy pi (speed 1 - f^2).
Pair: comp = 2 c1 + c2 (c = 0: R, 1: L), total momentum K (conjugate to X = (x1 + x2)/2), relative coordinate r = x1 - x2.
  worlds coin, A: both walkers on even cells at even ticks, r = 2 (j - M/2), two-step operator (nstep = 2).
  world S: r any integer in [-L, L], one-step operator (nstep = 1), 16 internal states.
Bonds (phase exp(i Phi), Phi = phi f^n, applied after the coin and before the hop):
  'opp'   same cell, opposite movers (RL, LR)             'all'  same cell, any movers (K4's bond)
  'tick'  world S: same cell, opposite movers, any flags, per tick
  'cross' world S: opposite movers, Phi/2 when the hop about to happen brings rho = x_R - x_L from < 0 to >= 0 (arrival)
          plus Phi/2 when it takes rho from <= 0 to > 0 (departure): every crossing collects exactly Phi."""
import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl


def C2(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, 1j*s], [1j*s, c]])


def angles(m, f, world):
    chi = math.acos(min(1.0, f*f)) if world == 'A' else 0.0
    return m*f + chi, m*f - chi                             # even cells, odd cells


def _step_even(th, K, cph, bond, M):
    J0 = M//2
    coin = sp.kron(sp.csr_matrix(np.kron(C2(th), C2(th))), sp.identity(M, format='csr'), format='csr')
    d = np.ones(4*M, complex)
    for k in {'all': (0, 1, 2, 3), 'opp': (1, 2), 'none': ()}[bond]:
        d[k*M + J0] = cph
    I = sp.identity(M, format='csr', dtype=complex)
    j = np.arange(M)
    up = sp.csr_matrix((np.ones(M, complex), ((j + 1) % M, j)), shape=(M, M))       # j -> j + 1
    shift = sp.block_diag([np.exp(-1j*K)*I, up, up.T, np.exp(1j*K)*I], format='csr')
    return shift @ sp.diags(d) @ coin


def W_even(m, f, world, K, Phi, bond, M):
    the, tho = angles(m, f, world)
    cph = np.exp(1j*Phi)
    return (_step_even(tho, K, cph, bond, M) @ _step_even(the, K, cph, bond, M)).tocsc()


OMEGA0 = math.pi/2      # world S: half the quasi-energy distance from the low band to its partner band at k = 0 (set by the caller)


def F_flag(f):
    """flag coin of world S.  OMEGA0 = pi/2: the reflection 2|s><s| - 1, s = (f, sqrt(1 - f^2)) (partner band at quasi-energy pi).
    Other OMEGA0 ('S2'): exp(i w0) [[a, b], [-b, conj a]], a = cos w0 - i (2 f^2 - 1) sin w0, b = 2 f sqrt(1 - f^2) sin w0:
    low band still E(0) = 0 with speed f^2, partner band at -2 w0, curvature cot(w0) f^2 (1 - f^2) at k = 0."""
    if OMEGA0 == math.pi/2:
        s = np.array([f, math.sqrt(max(0.0, 1 - f*f))])
        return 2*np.outer(s, s) - np.eye(2)
    w0 = OMEGA0
    a, b = math.cos(w0) - 1j*(2*f*f - 1)*math.sin(w0), 2*f*math.sqrt(max(0.0, 1 - f*f))*math.sin(w0)
    return np.exp(1j*w0)*np.array([[a, b], [-b, np.conj(a)]])


def s_flag(f):
    """flag state of the low band at k = 0 (eigenvector of F_flag with eigenvalue 1); conjugated for use in projections"""
    lam, vec = np.linalg.eig(F_flag(f))
    v = vec[:, int(np.argmin(np.abs(lam - 1)))]
    return np.conj(v/np.linalg.norm(v))


def W_stay(m, f, K, Phi, rule, L):
    nr = 2*L + 1
    A = np.kron(C2(m*f), F_flag(f))                         # a = 2 mover + flag (flag 0: go, 1: wait)
    AA = sp.kron(sp.csr_matrix(np.kron(A, A)), sp.identity(nr, format='csr'), format='csr')
    r, i = np.arange(nr) - L, np.arange(nr)
    rows, cols, vals = [], [], []
    d = np.ones(16*nr, complex)
    for a1 in range(4):
        mv1, fl1 = a1 >> 1, a1 & 1
        d1 = (1 - 2*mv1)*(1 - fl1)
        for a2 in range(4):
            mv2, fl2 = a2 >> 1, a2 & 1
            d2 = (1 - 2*mv2)*(1 - fl2)
            base = (a1*4 + a2)*nr
            rows.append(base + (i + d1 - d2) % nr)
            cols.append(base + i)
            vals.append(np.full(nr, np.exp(-1j*K*(d1 + d2)/2)))
            if mv1 != mv2 and rule != 'none':
                if rule == 'tick':
                    ph = Phi*(r == 0)
                else:
                    rho = r if mv1 == 0 else -r
                    drho = (1 - fl1) + (1 - fl2)
                    ph = 0.5*Phi*(((rho < 0) & (rho + drho >= 0)).astype(float) + ((rho <= 0) & (rho + drho > 0)))
                d[base:base + nr] = np.exp(1j*ph)
    shift = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(16*nr, 16*nr))
    return (shift @ sp.diags(d) @ AA).tocsc()


# ------------------------------------------------------------------ bound state: find, then follow
def _eigs(W, sigma, k, v0=None, tol=1e-13, maxiter=2000):
    try:
        lam, vec = spl.eigs(W, k=k, sigma=sigma, which='LM', v0=v0, tol=tol, ncv=max(32, 4*k), maxiter=maxiter)
    except spl.ArpackNoConvergence as e:                    # clustered box levels: keep what did converge
        lam, vec = e.eigenvalues, e.eigenvectors
    return lam, vec/np.sqrt((np.abs(vec)**2).sum(0))


def find_bound(W, nstep, Elo, Ehi, score, ng=10, k=8, guess=None, choose=None, tol=1e-13, maxiter=2000):
    """scan shifts across (Elo, Ehi) (energies per tick), or use one shift at guess; return (score, E, vector) of the state in
    the window with the largest score, or of the one picked by choose(list of (E, vector, score))"""
    rng = np.random.default_rng(1)
    v0 = rng.normal(size=W.shape[0]) + 1j*rng.normal(size=W.shape[0])      # fixed seed; a symmetric start vector can miss a symmetry sector
    cand = []
    for Eg in (np.linspace(Elo, Ehi, ng + 2)[1:-1] if guess is None else [guess]):
        lam, vec = _eigs(W, np.exp(-1j*(nstep*Eg + 1e-7)), k, v0, tol, maxiter)
        E = -np.angle(lam)/nstep
        for a in range(len(E)):
            if Elo < E[a] < Ehi and not any(abs(E[a] - c[0]) < 1e-9 for c in cand):
                cand.append((float(E[a]), vec[:, a].copy(), score(vec[:, a])))
    if not cand:
        return -1.0, None, None
    i = int(np.argmax([c[2] for c in cand])) if choose is None else choose(cand)
    if i is None:
        return -1.0, None, None
    return cand[i][2], cand[i][0], cand[i][1]


def follow(W, nstep, Eprev, ref, k=4):
    lam, vec = _eigs(W, np.exp(-1j*(nstep*Eprev + 1e-7)), k, ref)
    if len(lam) == 0:
        raise RuntimeError('follow: nothing converged')
    ov = np.abs(ref.conj() @ vec)
    a = int(np.argmax(ov))
    return float(-np.angle(lam[a])/nstep), vec[:, a], float(ov[a])


class Pair:
    """one two-walker system: build(K, f, phi) -> sparse W;  E(K, f, phi) follows the bound state found at (0, f0, phi0)"""

    def __init__(self, build, nstep, score, f0, phi0, m, theta_thr, guess=None, window=(0.05, 1 - 1e-9), choose=None, scan=None, kfollow=4, state=None):
        self.build, self.nstep, self.f0, self.phi0, self.m, self.kfollow = build, nstep, f0, phi0, m, kfollow
        W, win = build(0.0, f0, phi0), (window[0]*theta_thr, window[1]*theta_thr)
        scan = scan or {}
        self.scanned = guess is None
        if state is not None:                               # a state already found by scan_states
            self.score0, self.E0, self.v0 = score(state[1]), state[0], state[1]
            self.E0, self.v0, _ov = follow(W, nstep, self.E0, self.v0, kfollow)
            self.found, self.min_overlap, self.solves, self.scanned = True, 1.0, 0, False
            return
        if guess is not None:                               # one shift at the guess; fall back to the scan if nothing bound is there
            self.score0, self.E0, self.v0 = find_bound(W, nstep, *win, score, guess=guess, choose=choose, **scan)
            self.scanned = self.E0 is None or self.score0 < 1e-3
        if self.scanned:
            self.score0, self.E0, self.v0 = find_bound(W, nstep, *win, score, choose=choose, **scan)
        self.found = self.E0 is not None
        if self.found and scan:                             # the scan may be loose: refine on the state itself
            self.E0, self.v0, _ov = follow(W, nstep, self.E0, self.v0, kfollow)
        self.min_overlap, self.solves = 1.0, 0

    def E(self, K=0.0, f=None, phi=None):
        if K == 0.0 and f is None and phi is None:
            return self.E0
        E, _v, ov = follow(self.build(K, self.f0 if f is None else f, self.phi0 if phi is None else phi), self.nstep, self.E0, self.v0, self.kfollow)
        self.min_overlap = min(self.min_overlap, ov)
        self.solves += 1
        return E

    def band(self, dl=1e-3):
        """energy, curvature in K (Richardson, steps h and 2h), weight dE/dln f, s = -dlnE/dln phi, at K = 0"""
        h = 0.05*self.m
        E0, E1, E2, Em = self.E0, self.E(h), self.E(2*h), self.E(-h)
        Epp = (16*(E1 - E0) - (E2 - E0))/(6*h*h)
        wt = (self.E(f=self.f0*math.exp(dl)) - self.E(f=self.f0*math.exp(-dl)))/(2*dl)
        s = -(self.E(phi=self.phi0*math.exp(dl)) - self.E(phi=self.phi0*math.exp(-dl)))/(2*dl)/E0
        return dict(E=E0, Epp=Epp, inertia=1/Epp, weight=wt, s=s, sym=abs(Em - E1), Epp_h=2*(E1 - E0)/(h*h))


# ------------------------------------------------------------------ free walker (same finite differences)
def free_E(k, f, m, world):
    if world == 'S':
        U = np.diag([np.exp(-1j*k), 1.0, np.exp(1j*k), 1.0]) @ np.kron(C2(m*f), F_flag(f))
        E = -np.angle(np.linalg.eigvals(U))
        return float(E[np.argmin(np.abs(E - math.hypot(m*f, f*f*k)))])
    the, tho = angles(m, f, world)
    S = np.diag([np.exp(-1j*k), np.exp(1j*k)])
    return float(np.max(-np.angle(np.linalg.eigvals(S @ C2(tho) @ S @ C2(the)))))/2


def free_band(m, f0, world, dl=1e-3):
    h = 0.05*m
    E0, E1, E2 = (free_E(k, f0, m, world) for k in (0.0, h, 2*h))
    Epp = (16*(E1 - E0) - (E2 - E0))/(6*h*h)
    wt = (free_E(0.0, f0*math.exp(dl), m, world) - free_E(0.0, f0*math.exp(-dl), m, world))/(2*dl)
    return dict(E=E0, Epp=Epp, inertia=1/Epp, weight=wt, a=wt*Epp)


# ------------------------------------------------------------------ scores and diagnostics
def score_even(M):
    return lambda v: float((np.abs(v.reshape(4, M)[:, M//2])**2).sum())


def score_stay(L, f):
    s = s_flag(f)

    def sc(v):
        amp = np.einsum('afbgr,f,g->abr', v.reshape(2, 2, 2, 2, 2*L + 1), s, s)
        return float((np.abs(amp[:, :, L - 2:L + 3])**2).sum())
    return sc


def tail_even(v, M):
    """probability within the outer tenth of the box (both ends)"""
    p = (np.abs(v.reshape(4, M))**2).sum(0)
    w = max(1, M//20)
    return float(p[:w].sum() + p[-w:].sum())


def tail_stay(v, L):
    p = (np.abs(v.reshape(16, 2*L + 1))**2).sum(0)
    w = max(1, (2*L + 1)//20)
    return float(p[:w].sum() + p[-w:].sum())


def ss_share(v, L, f):
    """share of the state with both flags in the low-band state |s>"""
    s = s_flag(f)
    amp = np.einsum('afbgr,f,g->abr', v.reshape(2, 2, 2, 2, 2*L + 1), s, s)
    return float((np.abs(amp)**2).sum())


def choose_shallow(L, f, ss_min=0.8, tail_max=1e-2):
    """world S has several states bound at the contact; take the shallowest one that is localised and has both flags in the low band"""
    def ch(cand):
        ok = [i for i, (E, v, sc) in enumerate(cand) if ss_share(v, L, f) >= ss_min and tail_stay(v, L) <= tail_max]
        return max(ok, key=lambda i: cand[i][0]) if ok else None
    return ch


def scan_states(W, nstep, Elo, Ehi, ng=14, k=3, tol=1e-9, maxiter=40):
    """all distinct eigenstates met by a scan of shifts across (Elo, Ehi): list of (E per tick, vector), sorted by E"""
    rng = np.random.default_rng(1)
    v0 = rng.normal(size=W.shape[0]) + 1j*rng.normal(size=W.shape[0])
    out = []
    for Eg in np.linspace(Elo, Ehi, ng):
        lam, vec = _eigs(W, np.exp(-1j*(nstep*Eg + 1e-7)), k, v0, tol, maxiter)
        for a, E in enumerate(-np.angle(lam)/nstep):
            if Elo < E < Ehi and not any(abs(E - c[0]) < 1e-7 for c in out):
                out.append((float(E), vec[:, a].copy()))
    return sorted(out, key=lambda c: c[0])
