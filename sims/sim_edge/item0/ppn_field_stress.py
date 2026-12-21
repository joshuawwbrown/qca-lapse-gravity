"""Item 0: regression of beta and gamma when the field's own stress feeds the tallies.   (G = c = 1)

Model under test (ten tallies, each  box hb^{mu nu} = -16 pi S^{mu nu}, read exponentially):
    g00 = -exp(-(hb00 + hb_kk)/2),   g_ij = exp(hb00/2 - hb_kk/6) delta_ij  (+ traceless part, second order)
    S^00 = rho*(1 + v^2/2 + kappa U) + a |grad U|^2 / (8 pi)
    S^0i = rho* v^i                        (link tallies; lam = 0 switches them off)
    S^ij = rho* v^i v^j + b (1/4 pi)(d_i U d_j U - delta_ij |grad U|^2 / 2)
Parts
  A  symbolic: PPN parameters as functions of (kappa, a, b)             (extends checks4/p1a)
  B  radial numerical solve of the three Poisson problems for a static body; beta, gamma fitted from the solved
     metric; perihelion advance of a test body integrated in the solved metric  (extends checks4/p1c item 4)
  C  N-body: every body moves on the geodesic of the 1PN metric of the others (complex-step Euler-Lagrange).
     Validated against the accelerations of the checks4/p1b Lagrangian, then periastron advance against mass
     ratio, centre-of-mass drift and the Nordtvedt test for each variant            (extends checks4/p1b)
Output: results/item0.json, results/item0.txt.   Run: python3 ppn_field_stress.py
"""
import json, os, sys, time
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp, cumulative_simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
sys.argv_full = list(sys.argv); sys.argv = sys.argv[:1]
import p1b_core as P1B
import thresholds as TH

T0 = time.time()
OUT = {}
LINES = []


def say(s=''):
    LINES.append(s); print(s, flush=True)


# ====================================================================================== A. symbolic
def part_A():
    say("A. symbolic PPN matching, sources S00 = rho*(1 + v^2/2 + kappa U) + a|grad U|^2/8pi, S_ij = rho* v v + b t_ij(+)")
    U, kap, a, b = sp.symbols('U kappa a b')
    Phi2 = sp.Symbol('Phi2')                       # potential of rho* U
    hb00 = 4*U + 4*kap*Phi2 - a*U**2 + 2*a*Phi2    # lap(U^2) = 2|grad U|^2 - 8 pi rho U
    hbkk = b*(U**2 - 2*Phi2)                       # lap hb_kk = -16 pi b t_kk = 2 b |grad U|^2
    eps = sp.Symbol('epsilon')
    sub = {U: eps*U, Phi2: eps**2*Phi2}
    g00 = sp.expand(sp.series(-sp.exp(-(hb00 + hbkk).subs(sub)/2), eps, 0, 3).removeO().subs(eps, 1))
    gij = sp.expand(sp.series(sp.exp((hb00/2 - hbkk/6).subs(sub)), eps, 0, 2).removeO().subs(eps, 1))
    beta = sp.simplify(-g00.coeff(U, 2)/2); gamma = sp.simplify(gij.coeff(U, 1)/2)
    cPhi2 = sp.simplify(g00.coeff(Phi2, 1))        # coefficient of Phi2 in g00, conserved-density convention
    z2 = sp.Symbol('zeta2')
    # Will's standard PPN g00 with rho* potentials: coefficient of Phi2 is 2(1 - 2 beta + zeta2 + xi), xi = 0 here
    zeta2 = sp.simplify(sp.solve(sp.Eq(2*(1 - 2*beta + z2), cPhi2), z2)[0])
    say(f"   g00 = {g00}")
    say(f"   beta = {beta},  gamma = {gamma},  zeta2 = {zeta2};  S00 conserved (monopole = M + T + W) iff a = -1 - 2 kappa")
    # full matching as in p1a, velocity and pressure terms: h00 source = S00 + S_kk -> k1 = 3/2, k3 = 1, k4 = 3
    al1, al2, al3, z1, z3, z4, xi = sp.symbols('alpha1 alpha2 alpha3 zeta1 zeta3 zeta4 xi')
    lam = sp.Symbol('lambda')                      # 1: link tallies (g0i = -4 V_i), 0: scalar retardation only
    k1, k3, k4 = sp.Rational(3, 2), 1, 3
    model = dict(Phi1=1 + 2*k1, Phi2=6 + cPhi2, Phi3=2*k3, Phi4=2*k4, A=0,
                 V=sp.Rational(1, 2) - 4*lam, W=-sp.Rational(1, 2), PhiW=0)
    ppn = dict(Phi1=2 + 2 + al3 + z1 - 2*xi, Phi2=2*(3 - 2*beta + 1 + z2 + xi), Phi3=2*(1 + z3), Phi4=2*(3 + 3*z4 - 2*xi),
               A=-(z1 - 2*xi), V=-(4 + 3 + al1 - al2 + z1 - 2*xi)/2, W=-(1 + al2 - z1 + 2*xi)/2, PhiW=-2*xi)
    sol = sp.solve([sp.Eq(ppn[q], model[q]) for q in model], [al1, al2, al3, z1, z2, z3, z4, xi], dict=True)[0]
    say("   all ten PPN parameters (gamma = 1): " + ", ".join(f"{q} = {sp.simplify(sol[q])}" for q in (al1, al2, al3, xi, z1, z2, z3, z4)))
    rows = {}
    say("   variant                                              kappa  a   b  | beta   zeta2  alpha1(links on/off)  | pre-registered beta, zeta2 | perihelion (2+2g-b)/3 | Nordtvedt eta (links on)")
    for name, (k_, a_, b_, bpred, zpred) in TH.I0_VARIANTS.items():
        s_ = {kap: k_, a: a_, b: b_}
        be = float(beta.subs(s_)); ze = float(sol[z2].subs(s_))
        a1_on = float(sol[al1].subs(lam, 1)); a1_off = float(sol[al1].subs(lam, 0))
        eta = 4*be - 1 - 3 - a1_on - ze/3
        ok = abs(be - bpred) < 1e-12 and abs(ze - zpred) < 1e-12
        rows[name] = dict(kappa=k_, a=a_, b=b_, beta=be, gamma=1.0, zeta2=ze, alpha1_links_on=a1_on, alpha1_links_off=a1_off,
                          perihelion_factor=(2 + 2 - be)/3, nordtvedt_eta_links_on=eta, matches_prereg=ok,
                          energy_conserved=(a_ == -1 - 2*k_))
        say(f"   {name:52s} {k_:3d} {a_:3d} {b_:3d}  | {be:5.3f}  {ze:+5.2f}  {a1_on:+.0f} / {a1_off:+.0f}"
            f"              | {bpred:5.2f}, {zpred:+d}  {'same' if ok else 'DIFFERENT'}   | {(4 - be)/3:6.4f}                | {eta:+6.3f}")
    OUT['A'] = dict(beta=str(beta), gamma=str(gamma), zeta2=str(zeta2), variants=rows)
    return rows


# ====================================================================================== B. radial solve
def radial_solve(kappa, a, b, M=1.0, Rs=500.0, n=60001, rmax=1e9):
    """Static uniform-density ball (rest mass M, radius Rs).  Returns r and the two metric functions."""
    r = np.geomspace(1e-3*Rs, rmax, n); lr = np.log(r)
    rho = np.where(r < Rs, 3*M/(4*np.pi*Rs**3), 0.0)
    # smooth the edge over a few grid cells so Simpson sees a continuous integrand
    w = 0.02*Rs; rho = 3*M/(4*np.pi*Rs**3)*0.5*(1 - np.tanh((r - Rs)/w))
    def inner(q):          # Int_0^r 4 pi q r'^2 dr'   (log grid: dr = r dlnr)
        return cumulative_simpson(4*np.pi*q*r**3, x=lr, initial=0) + 4*np.pi*q[0]*r[0]**3/3
    def outer(q, tail):    # Int_r^inf 4 pi q r' dr' ; tail = analytic value beyond rmax
        tot = cumulative_simpson(4*np.pi*q*r**2, x=lr, initial=0)
        return tot[-1] - tot + tail
    def poisson(q, tail=0.0):   # solves lap F = -4 pi q, F -> 0 at infinity
        return inner(q)/r + outer(q, tail)
    m = inner(rho); m *= M/m[-1]                       # enclosed rest mass, normalised
    rho = rho*M/inner(rho)[-1]
    Up = -m/r**2                                       # dU/dr
    U = poisson(rho)
    gU2 = Up**2
    # sources: lap hb00 = -16 pi [rho(1 + kappa U) + a gU2/(8 pi)],  lap hb_kk = -16 pi b t_kk = +2 b gU2
    tail = M*M/(2*rmax**2)                             # Int_rmax^inf (M/r^2)^2 r dr
    hb00 = 4*poisson(rho*(1 + kappa*U)) + 4*a*poisson(gU2/(8*np.pi), 4*np.pi*tail/(8*np.pi))
    hbkk = -4*b*poisson(gU2/(8*np.pi), 4*np.pi*tail/(8*np.pi))
    A = np.exp(-(hb00 + hbkk)/2)                       # -g00
    psi = np.exp(hb00/2 - hbkk/6)                      # isotropic part of g_ij
    return r, A, psi, m[-1]


def fit_beta_gamma(r, A, psi, Rs):
    sel = (r > 20*Rs) & (r < 2000*Rs)
    x = 1/r[sel]
    c = np.polyfit(x, 1 - A[sel], 3)                   # 1 - A = 2 Meff x - 2 beta Meff^2 x^2 + ...
    Meff = c[-2]/2; beta = -c[-3]/(2*Meff**2)
    c2 = np.polyfit(x, psi[sel] - 1, 3); gamma = c2[-2]/(2*Meff)
    return Meff, beta, gamma


def perihelion_ratio(r, A, psi, Meff, a_orb=20000.0, e=0.4, norb=6):
    """Test body in ds^2 = -A dt^2 + psi dx^2 (numerically solved A, psi): H = sqrt(A (1 + p^2/psi)), planar orbit."""
    lr = np.log(r); sA = CubicSpline(lr, np.log(A)); sP = CubicSpline(lr, np.log(psi))
    def H_parts(rr):
        l = np.log(rr); return np.exp(sA(l)), np.exp(sP(l)), sA(l, 1)/rr, sP(l, 1)/rr      # A, psi, dlnA/dr, dlnpsi/dr
    rp = a_orb*(1 - e); vp = np.sqrt(Meff*(1 + e)/rp)
    A0, p0, _, _ = H_parts(rp)
    g = 1/np.sqrt(1 - p0*vp*vp/A0)                     # coordinate speed vp -> conserved L = psi r^2 phidot * E/A
    E0 = np.sqrt(A0)*g; L = p0*rp*vp*E0/A0
    def rhs(t, y):
        rr, pr, ph = y; A_, P_, dA, dP = H_parts(rr)
        p2 = pr*pr + L*L/(rr*rr); H = np.sqrt(A_*(1 + p2/P_))
        dr = A_*pr/(P_*H); dph = A_*L/(P_*rr*rr*H)
        dpr = -(0.5*H*dA + A_/(2*H)*(-p2/P_*dP - 2*L*L/(P_*rr**3)))
        return [dr, dpr, dph]
    Tper = 2*np.pi*np.sqrt(a_orb**3/Meff)
    ev = lambda t, y: y[1]; ev.direction = 1           # p_r goes - -> + at periastron
    sol = solve_ivp(rhs, [0, (norb + 0.3)*Tper], [rp, 0.0, 0.0], method='DOP853', rtol=1e-13, atol=1e-16, events=ev)
    ph = sol.y_events[0][:, 2]
    ph = ph[sol.t_events[0] > 0.5*Tper]
    adv = (ph[-1] - ph[0])/(len(ph) - 1) - 2*np.pi if len(ph) > 1 else ph[0] - 2*np.pi
    return adv/(6*np.pi*Meff/(a_orb*(1 - e*e)))


def part_B(rowsA):
    say("\nB. radial numerical solve (uniform ball, Rs = 500 M) and a test-body orbit in the solved metric (a = 20000 M, e = 0.4)")
    say("   variant                                              | M_eff/M     beta(fit)  gamma(fit) | perihelion advance/(6 pi M/p)   (2+2g-b)/3 | within tolerance")
    res = {}
    for name, (k_, a_, b_, bpred, zpred) in TH.I0_VARIANTS.items():
        r, A, psi, M = radial_solve(k_, a_, b_)
        Meff, be, ga = fit_beta_gamma(r, A, psi, 500.0)
        per = perihelion_ratio(r, A, psi, Meff)
        okb = abs(be - bpred) <= TH.I0_BETA_TOL; okg = abs(ga - 1) <= TH.I0_GAMMA_TOL; okp = abs(per - (4 - bpred)/3) <= TH.I0_PERI_TOL
        res[name] = dict(Meff=Meff, beta_fit=be, gamma_fit=ga, perihelion_ratio=per, perihelion_pred=(4 - bpred)/3,
                         beta_ok=bool(okb), gamma_ok=bool(okg), perihelion_ok=bool(okp))
        say(f"   {name:52s} | {Meff:9.6f}   {be:8.5f}   {ga:8.5f}   | {per:8.5f}                        {(4 - bpred)/3:7.4f}    | "
            f"beta {'PASS' if okb else 'FAIL'}, gamma {'PASS' if okg else 'FAIL'}, perihelion {'PASS' if okp else 'FAIL'}")
    OUT['B'] = res
    return res


# ====================================================================================== C. geodesic N-body
class GeoSys:
    """Bodies on geodesics of the model's 1PN metric (harmonic gauge), parameters:
       beta, kappa_eff = kappa + (a - b)/2, lam (1: link tallies feed g0i = -4 V_i; 0: none)."""
    def __init__(self, m, beta, kappa_eff, lam):
        self.m = np.asarray(m, float); self.n = len(m); self.beta, self.ke, self.lam = beta, kappa_eff, lam

    def newton(self, X):
        d = X[:, None, :] - X[None, :, :]; r = np.sqrt((d*d).sum(-1)); np.fill_diagonal(r, 1.0)
        w = self.m[None, :]/r**3*(1 - np.eye(self.n))
        return -(w[..., None]*d).sum(1)

    def pots(self, X):
        d = X[:, None, :] - X[None, :, :]; r = np.sqrt((d*d).sum(-1)); np.fill_diagonal(r, 1.0)
        return ((self.m[None, :]/r)*(1 - np.eye(self.n))).sum(1)

    def L(self, a, xf, vf, X, V, Ub, Ab):
        """Lagrangian per unit mass of body a at field point xf with velocity vf; sources X, V with their own
        potentials Ub and Newtonian accelerations Ab held as source data (not differentiated w.r.t. xf)."""
        tot = 0.5*(vf*vf).sum() + 0.125*(vf*vf).sum()**2
        U = 0.0
        for b in range(self.n):
            if b == a: continue
            d = xf - X[b]; r = np.sqrt((d*d).sum()); nn = d/r; vb = V[b]
            U = U + self.m[b]/r
            tot = tot + self.m[b]/r*(1 + 2*(vb*vb).sum() - 0.5*(nn*vb).sum()**2 + self.ke*Ub[b]
                                     + 1.5*(vf*vf).sum() - 4*self.lam*(vf*vb).sum()) - 0.5*self.m[b]*(nn*Ab[b]).sum()
        return tot + (0.5 - self.beta)*U*U

    def mom(self, a, xf, vf, X, V):
        U = 0.0; g = 0.0
        for b in range(self.n):
            if b == a: continue
            d = xf - X[b]; r = np.sqrt((d*d).sum()); U = U + self.m[b]/r; g = g - 4*self.lam*self.m[b]*V[b]/r
        return vf*(1 + 0.5*(vf*vf).sum() + 3*U) + g, U

    def acc(self, X, V):
        h = 1e-30
        AN = self.newton(X); Ub = self.pots(X)
        out = np.zeros_like(X)
        for a in range(self.n):
            grad = np.zeros(3)
            for i in range(3):
                xc = X[a].astype(complex); xc[i] += 1j*h
                grad[i] = self.L(a, xc, V[a].astype(complex), X, V, Ub, AN).imag/h
            # dp/dt with the body's own acceleration set to zero: complex step along the flow of everything else
            Xc = X + 1j*h*V; Vc = V + 1j*h*AN
            Vc_a = V[a].astype(complex)                      # own velocity not advanced (a_a = 0 here)
            pc, U = self.mom(a, Xc[a], Vc_a, Xc, Vc)
            dp0 = pc.imag/h
            v = V[a]; Mm = (1 + 0.5*v@v + 3*U.real)*np.eye(3) + np.outer(v, v)
            out[a] = np.linalg.solve(Mm, grad - dp0)
        return out

    def rhs(self, t, y):
        X = y[:3*self.n].reshape(-1, 3); V = y[3*self.n:].reshape(-1, 3)
        return np.concatenate([V.ravel(), self.acc(X, V).ravel()])

    def run(self, X, V, T, **kw):
        return solve_ivp(self.rhs, [0, T], np.concatenate([np.ravel(X), np.ravel(V)]), method='DOP853', rtol=1e-12, atol=1e-15,
                         dense_output=True, **kw)


def lagrangian_acc(X, V, m, C):
    """accelerations of the checks4/p1b Lagrangian: d/dt p(x, v) = F  ->  solve (dp/dv) a = F - (dp/dx) v.
    Central differences with steps scaled to the configuration (1e-4 of the typical crossing time and speed)."""
    m = np.asarray(m, float); n = len(m)
    p0, F = P1B.mom_force(X, V, m, C)
    def pflat(x, v): return P1B.mom_force(x.reshape(-1, 3), v.reshape(-1, 3), m, C)[0].ravel()
    x0, v0 = X.ravel().copy(), V.ravel().copy()
    vt = np.abs(v0).max(); tau = 1e-4*np.abs(x0).max()/vt; hv = 1e-4*vt
    dpdx_v = (pflat(x0 + tau*v0, v0) - pflat(x0 - tau*v0, v0))/(2*tau)
    J = np.zeros((3*n, 3*n))
    for k in range(3*n):
        e = np.zeros(3*n); e[k] = hv
        J[:, k] = (pflat(x0, v0 + e) - pflat(x0, v0 - e))/(2*hv)
    return np.linalg.solve(J, F.ravel() - dpdx_v).reshape(-1, 3)


def geo_periastron(S, m1, m2, a, e, norb=10):
    X, V = P1B.two_body_ic(m1, m2, a, e); Per = 2*np.pi*np.sqrt(a**3/(m1 + m2))
    def ev(t, y):
        d = y[0:3] - y[3:6]; w = y[6:9] - y[9:12]; return d@w
    ev.direction = 1
    sol = S.run(X, V, (norb + 0.5)*Per, events=ev)
    ok = sol.t_events[0] > 0.5*Per
    ye = sol.y_events[0][ok]
    d = ye[:, 3:6] - ye[:, 0:3]; ang = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    # centre-of-mass position at the last periastron (momentum conservation check), per orbit, in units of a
    yend = sol.y[:, -1]; cm = (m1*yend[0:3] + m2*yend[3:6])/(m1 + m2)
    cm0 = (m1*X[0] + m2*X[1])/(m1 + m2)
    return (ang[-1] - ang[0])/(len(ang) - 1), np.linalg.norm(cm - cm0)/a/(norb + 0.5)


def part_C(rowsA, validate_only=False):
    say("\nC. N-body on geodesics of the model's own 1PN metric")
    rng = np.random.default_rng(0)
    m = np.array([1.0, 0.3, 0.02, 0.5]); X = rng.normal(size=(4, 3))*400; V = rng.normal(size=(4, 3))*0.03
    val = {}
    for lab, C, lam in (("GR / model + link tallies (C = -7/2)", -3.5, 1), ("scalar T layer only (C = +1/2)", 0.5, 0)):
        S = GeoSys(m, 1.0, -1.0, lam)
        ag = S.acc(X, V); al = lagrangian_acc(X, V, m, C); an = S.newton(X)
        pn = np.abs(al - an).max(); err = np.abs(ag - al).max()/pn
        val[lab] = dict(rel_err_of_1PN_part=float(err), size_1PN_over_newton=float(pn/np.abs(an).max()))
        say(f"   validation, {lab:38s}: max |a_geodesic - a_Lagrangian(p1b)| / max |1PN part| = {err:.2e}"
            f"   (required <= {TH.I0_EOM_VALIDATION:g}): {'PASS' if err <= TH.I0_EOM_VALIDATION else 'FAIL'}")
    OUT['C_validation'] = val
    # added after seeing the FAIL above (not pre-registered): the two formulations are both 1PN-accurate and differ at
    # the next order, so the pre-registered 1e-6 could never be met at v^2 ~ U ~ 1e-3.  Scaling check: stretch the
    # configuration by s and slow it by sqrt(s) (v^2 and U both fall as 1/s); a 2PN difference falls as 1/s
    # relative to the 1PN part.
    scal = []
    for s_ in (1.0, 4.0, 16.0, 64.0):
        Xs, Vs = X*s_, V/np.sqrt(s_)
        row = [s_]
        for C, lam in ((-3.5, 1), (0.5, 0)):
            S = GeoSys(m, 1.0, -1.0, lam); ag = S.acc(Xs, Vs); al = lagrangian_acc(Xs, Vs, m, C); an = S.newton(Xs)
            row.append(float(np.abs(ag - al).max()/np.abs(al - an).max()))
        scal.append(row)
    say("   post-hoc scaling check (positions x s, speeds / sqrt s): relative difference of the 1PN parts, [C=-7/2, C=+1/2]: "
        + "; ".join(f"s={r_[0]:g}: {r_[1]:.1e}, {r_[2]:.1e}" for r_ in scal))
    slope = [np.polyfit(np.log([r_[0] for r_ in scal]), np.log([r_[k] for r_ in scal]), 1)[0] for k in (1, 2)]
    say(f"   fitted power of s: {slope[0]:+.2f}, {slope[1]:+.2f}  (a second-order difference gives -1; a wrong 1PN term would give 0)")
    OUT['C_validation_scaling'] = dict(rows=scal, slopes=slope)
    if validate_only:
        return
    a_orb, e = 2000.0, 0.4; p_ = a_orb*(1 - e*e)
    say(f"\n   periastron advance per orbit / (6 pi M / p), a = {a_orb:g}, e = {e}; 'base' = same code with beta = 1, zeta2 = 0")
    say("   variant (link tallies on)                            mass ratio | measured  minus base  | PPN formula minus 1: (1-beta)/3 + zeta2 nu/3 | match | CM drift per orbit / a")
    res = {}
    base = {}
    for (m1, m2) in ((1.0, 1e-7), (1.0, 0.25), (1.0, 1.0)):
        S = GeoSys([m1, m2], 1.0, -1.0, 1)
        base[(m1, m2)] = geo_periastron(S, m1, m2, a_orb, e)
    for name, (k_, a_, b_, bpred, zpred) in TH.I0_VARIANTS.items():
        be = rowsA[name]['beta']; ze = rowsA[name]['zeta2']
        res[name] = []
        for (m1, m2) in ((1.0, 1e-7), (1.0, 0.25), (1.0, 1.0)):
            M = m1 + m2; nu = m1*m2/M**2; gr = 6*np.pi*M/p_
            S = GeoSys([m1, m2], be, k_ + (a_ - b_)/2, 1)
            adv, cm = geo_periastron(S, m1, m2, a_orb, e)
            meas = adv/gr; diff = (adv - base[(m1, m2)][0])/gr
            pred = (1 - be)/3 + ze*nu/3
            ok = abs(diff - pred) <= TH.I0_TWOBODY_TOL
            res[name].append(dict(m2_over_m1=m2/m1, nu=nu, advance_ratio=meas, minus_base=diff, formula_minus_1=pred, ok=bool(ok), cm_drift=cm))
            say(f"   {name:52s} {m2/m1:8.1e}   | {meas:7.4f}   {diff:+7.4f}    | {pred:+7.4f}                                      | {'PASS' if ok else 'FAIL'}  | {cm:.2e}")
    OUT['C_periastron'] = res
    # Nordtvedt: tight equal-mass binary released at rest 1000 units from a unit mass (as checks4/p1b T3)
    say("\n   Nordtvedt test (binary m = 1e-3 each, d = 0.5, falling toward a unit mass 1000 away), link tallies on")
    say("   variant                                              | accel(binary)/accel(single body of 2m) - 1 | eta = -(that)/(m/2d) | PPN: 4 beta - gamma - 3 - alpha1 - zeta2/3")
    nres = {}
    def fall(S, single, mb=1e-3, d=0.5, D=1000.0, T=1500.0, normal=False):
        vrel = np.sqrt(2*mb/d)
        if single:
            X = np.array([[0, 0, 0.], [D, 0, 0]]); V = np.zeros((2, 3))
        elif normal:      # orbit plane normal to the pull
            X = np.array([[0, 0, 0.], [D, d/2, 0], [D, -d/2, 0]]); V = np.array([[0, 0, 0.], [0, 0, vrel/2], [0, 0, -vrel/2]])
        else:
            X = np.array([[0, 0, 0.], [D + d/2, 0, 0], [D - d/2, 0, 0]]); V = np.array([[0, 0, 0.], [0, vrel/2, 0], [0, -vrel/2, 0]])
        sol = S.run(X, V, T); ts = np.linspace(0, T, 3001)
        xs = np.array([sol.sol(t)[:3*S.n].reshape(-1, 3) for t in ts])
        s_ = D - (xs[:, 1:, 0].mean(1) - xs[:, 0, 0])
        A_ = np.stack([0.5*ts**2, ts**4], 1); return np.linalg.lstsq(A_, s_, rcond=None)[0][0]
    for name, (k_, a_, b_, bpred, zpred) in TH.I0_VARIANTS.items():
        be = rowsA[name]['beta']; ze = rowsA[name]['zeta2']; ke = k_ + (a_ - b_)/2
        fb = fall(GeoSys([1.0, 1e-3, 1e-3], be, ke, 1), False); fs = fall(GeoSys([1.0, 2e-3], be, ke, 1), True)
        ratio = fb/fs - 1; eta = -ratio/(1e-3/(2*0.5)); pred = 4*be - 1 - 3 - ze/3
        nres[name] = dict(ratio_minus_1=ratio, eta_measured=eta, eta_ppn=pred)
        say(f"   {name:52s} | {ratio:+.4e}                                | {eta:+7.3f}              | {pred:+7.3f}")
        if name.startswith('shape stress only, plus') or name.startswith('matter only'):
            # post-hoc (after seeing -0.500 instead of -0.667): the zeta2 term acts through the anisotropic self-energy
            # tensor; a planar binary has <Omega_xx>/Omega = 1/2 (plane containing the pull) or 0 (plane normal to it),
            # an isotropic body 1/3.  Expected eta = 4 beta - 4 - zeta2 x that fraction.
            fbn = fall(GeoSys([1.0, 1e-3, 1e-3], be, ke, 1), False, normal=True)
            etan = -(fbn/fs - 1)/(1e-3/(2*0.5))
            nres[name].update(eta_plane_normal=etan, eta_pred_plane_containing=4*be - 4 - ze/2, eta_pred_plane_normal=4*be - 4,
                              eta_isotropic_average=(2*eta + etan)/3)
            say(f"      post-hoc, same variant: plane containing the pull predicts {4*be - 4 - ze/2:+.3f} (measured {eta:+.3f}); plane normal predicts "
                f"{4*be - 4:+.3f} (measured {etan:+.3f}); average over three orientations {(2*eta + etan)/3:+.3f} (isotropic formula {pred:+.3f})")
    OUT['C_nordtvedt'] = nres


if __name__ == '__main__':
    rows = part_A()
    if 'validate_only' in sys.argv_full:
        part_C(rows, validate_only=True); sys.exit(0)
    part_B(rows)
    part_C(rows)
    OUT['runtime_s'] = time.time() - T0
    say(f"\nruntime {OUT['runtime_s']:.0f} s")
    os.makedirs(os.path.join(HERE, '..', 'results'), exist_ok=True)
    json.dump(OUT, open(os.path.join(HERE, '..', 'results', 'item0.json'), 'w'), indent=1)
    open(os.path.join(HERE, '..', 'results', 'item0.txt'), 'w').write('\n'.join(LINES) + '\n')
    open(os.path.join(HERE, '..', 'results', 'timing.txt'), 'a').write(f"item0 ppn_field_stress.py {OUT['runtime_s']:.0f} s\n")
