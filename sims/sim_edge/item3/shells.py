"""Item 3 (Test 3, corrected): uniform universe plus one lump on radial shells, growth by creation.  G = c = 1.

Units: time in units of the starting age t_i = 1; matter-only schedule a = t^(2/3), H = 2/(3t), 4 pi rho_sched = (2/3)/t^2.

Cells and what they hold
  The grid is a set of comoving shells of cells.  A shell's physical volume V_i grows by creation at the cell birth
  rate theta_i (= 3H on the schedule).  Per shell: nu (T-level deviation), D (tally = potential); per face between
  shells: j (radial T current, normalised so that j is the pull per unit mass).  First-order transport:
      d nu/dt = -div j - s - alpha H nu          s = 4 pi (rho - rho_sched(t))        [the background rule]
      d j /dt = -grad nu - beta H j
      d D /dt = nu - gamma H D
  (alpha, beta, gamma) encode what a newborn cell inherits: 0 = the parent's value is copied (the quantity is
  unchanged at a fixed comoving cell); a positive number = the quantity is thinned at that multiple of H
  (beta = 2: a current is shared among the new parallel links, so the flux through a comoving surface is conserved;
  gamma = 1: the tally of a cell falls as 1/a under creation).
  Matter: dust surfaces that sit in their cells; they move through cells only with their peculiar velocity u,
      du/dt = g - H u   (velocity dilution, as required in sim_growth part 3),   g = j  (reading R1: current)
      or g = -grad D (reading R2: tally).
Variants
  ok    : scheduled creation (uniform), source rho - rho_sched
  dc    : "double counted": as ok, and the local birth rate also responds to local density with the second-order
          (Raychaudhuri) law  d theta/dt = -theta^2/3 - 4 pi rho
  dens  : density-driven creation alone: theta^2 = 24 pi rho locally (then s = 4 pi rho - theta^2/6 = 0: no tally pull)
  full  : scheduled creation, source = full rho (no subtraction), mirror outer boundary (stands for an infinite
          uniform universe)
Run: python3 shells.py -> results/item3.json, results/item3.txt
"""
import json, math, os, sys, time
import numpy as np
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, ROOT)
import thresholds as TH

T0 = time.time(); LINES = []
FOURPI = 4*math.pi
RHO_I = 1/(6*math.pi)                      # 4 pi rho = (2/3)/t^2 at t = 1


def say(s=''):
    LINES.append(s); print(s, flush=True)


INHERIT = {'copy everything (0,0,0)': (0, 0, 0),
           'shared current, copied tally (0,2,0)': (0, 2, 0),
           'shared current, tally thinned as 1/a (0,2,1)': (0, 2, 1),
           'current thinned as 1/a, copied tally (0,1,0)': (0, 1, 0)}


class Shells:
    def __init__(self, variant='ok', inherit=(0, 2, 1), reading='R1', delta0=TH.I3_DELTA0, sigma=0.01, cells_per_sigma=30,
                 nsig=7, static_mass=None, eps_uniform=0.0):
        self.variant, self.reading = variant, reading
        self.al, self.be, self.ga = inherit
        self.K = K = cells_per_sigma*nsig; self.dx = dx = sigma/cells_per_sigma; self.sigma = sigma
        self.t = 1.0
        rf = dx*np.arange(K + 1)
        self.V = FOURPI/3*(rf[1:]**3 - rf[:-1]**3)                 # physical shell volumes (a = 1 at start)
        self.V0 = self.V.copy()
        self.theta = np.full(K, 2.0)                               # 3H at t = 1
        self.nu = np.zeros(K); self.D = np.zeros(K); self.j = np.zeros(K + 1)
        self.static = static_mass
        # dust surfaces: Lagrangian radius q, enclosed mass fixed
        q = dx/2*np.arange(2*K + 1)
        self.Ms = RHO_I*(1 + eps_uniform)*FOURPI/3*q**3
        Dm = delta0*np.exp(-q*q/(2*sigma*sigma))                   # mean interior overdensity of the compensated lump
        chi = q*(1 + Dm)**(-1/3.0)
        self.eta = self._eta_of_vol(FOURPI/3*chi**3); self.eta[-1] = K
        self.u = np.zeros_like(q)
        self.fstar = cells_per_sigma//2                            # face at half a sigma: where the contrast is read
        self._geom(); self._deposit()
        # quasi-static start: Newtonian current and tally
        self.j[1:] = -self.dM[1:]/self.rf[1:]**2
        self.D = self._potential_from_j()
        if variant == 'full':
            self.j[:] = 0; self.D[:] = 0                           # the uniform part has no current; start the tally at 0
            self.j[1:] = -(self.Menc[1:] - RHO_I*self.cumV[1:])/self.rf[1:]**2
            self.D = self._potential_from_j()

    # ---------------------------------------------------------------- geometry and matter
    def _eta_of_vol(self, vol):
        cum = np.concatenate([[0], np.cumsum(self.V)])
        f = np.clip(np.searchsorted(cum, vol, side='right') - 1, 0, len(self.V) - 1)
        return f + (vol - cum[f])/self.V[f]

    def _geom(self):
        self.cumV = np.concatenate([[0], np.cumsum(self.V)])
        self.rf = (3*self.cumV/FOURPI)**(1/3.0)
        self.rc = 0.5*(self.rf[1:] + self.rf[:-1])
        self.A = FOURPI*self.rf**2

    def _surf_vol(self):
        f = np.minimum(self.eta.astype(int), self.K - 1)
        return self.cumV[f] + (self.eta - f)*self.V[f], f

    def _deposit(self):
        vs, _ = self._surf_vol()
        if self.static is not None:                                # a bound body: fixed physical mass profile at the centre
            Mb, rb = self.static
            x = self.rf/rb
            self.Menc = Mb*(np.vectorize(math.erf)(x/math.sqrt(2)) - math.sqrt(2/math.pi)*x*np.exp(-x*x/2))
            self.dM = self.Menc.copy()
            self.rho = np.diff(self.Menc)/self.V
            return
        self.Menc = np.interp(self.cumV, vs, self.Ms)
        self.rho = np.diff(self.Menc)/self.V
        rs = RHO_I/self.t**2
        if self.variant == 'full':
            self.dM = self.Menc.copy()
        else:
            self.dM = self.Menc - rs*self.cumV

    def _potential_from_j(self):
        """tally with -dD/dr = j and D = 0 at the outer edge (cell centres)"""
        jc = 0.5*(self.j[1:] + self.j[:-1]); dr = np.diff(self.rf)
        return np.cumsum((jc*dr)[::-1])[::-1] - 0.5*jc*dr

    def contrast(self):
        f = self.fstar
        return self.Menc[f]/(RHO_I/self.t**2*self.cumV[f]) - 1 if self.variant != 'full' else self.Menc[f]/(RHO_I/self.t**2*self.cumV[f]) - 1

    # ---------------------------------------------------------------- one step
    def step(self, dt):
        t = self.t; Hs = 2/(3*t); K = self.K
        # creation (second-order accurate in dt: the contrast is 1e-3, so volumes must be good to ~1e-7)
        if self.variant == 'dc':
            Mc = self.rho*self.V                                    # matter in each shell, frozen over the step
            k1 = -self.theta**2/3 - FOURPI*Mc/self.V
            thm = self.theta + 0.5*dt*k1; Vm = self.V*np.exp(0.5*dt*self.theta)
            k2 = -thm**2/3 - FOURPI*Mc/Vm
            self.V = self.V*np.exp(dt*thm); self.theta = self.theta + dt*k2
        elif self.variant == 'dens':
            Mc = self.rho*self.V                                    # d sqrt(V)/dt = sqrt(6 pi M) exactly
            self.V = (np.sqrt(self.V) + 0.5*np.sqrt(6*FOURPI*Mc)*dt)**2
            self.theta = np.sqrt(6*FOURPI*Mc/self.V)
        else:
            self.theta[:] = 3*Hs
            self.V = self.V0*(t + dt)**2                            # a^3 = t^2 on the schedule
        self.t = t + dt
        self._geom(); self._deposit()
        Hc = self.theta/3; Hf = np.concatenate([[Hc[0]], 0.5*(Hc[1:] + Hc[:-1]), [Hc[-1]]])
        if self.variant != 'dens':
            # fields (first-order transport)
            drf = self.rc[1:] - self.rc[:-1]
            self.j[1:K] += dt*(-(self.nu[1:] - self.nu[:-1])/drf - self.be*Hf[1:K]*self.j[1:K])
            self.j[0] = 0.0
            self.j[K] = 0.0 if self.variant == 'full' else self.nu[K - 1]        # mirror / outgoing
            S = FOURPI*np.diff(self.dM)
            self.nu += dt*(-(self.A[1:]*self.j[1:] - self.A[:-1]*self.j[:-1])/self.V - S/self.V - self.al*Hc*self.nu)
            self.D += dt*(self.nu - self.ga*Hc*self.D)
        if self.static is None:
            # matter moves through the cells with its peculiar velocity only
            vs, f = self._surf_vol(); rs_ = (3*vs/FOURPI)**(1/3.0)
            if self.variant == 'dens':
                g = 0.0
            elif self.reading == 'R1':
                g = np.interp(rs_, self.rf, self.j)
            else:
                gf = np.zeros(K + 1); gf[1:K] = -(self.D[1:] - self.D[:-1])/(self.rc[1:] - self.rc[:-1])
                if self.variant == 'full':
                    gf[K] = 0.0
                g = np.interp(rs_, self.rf, gf)
            self.u += dt*(g - Hc[f]*self.u)
            self.eta[:-1] += dt*FOURPI*rs_[:-1]**2*self.u[:-1]/self.V[f[:-1]]
            self.eta[0] = 0.0

    def run(self, a_end, record_every=200):
        hist = []
        n = 0
        while True:
            a = self.t**(2/3.0)
            if n % record_every == 0 or a >= a_end:
                f = self.fstar
                hist.append((self.t, a, self.contrast(), float(np.abs(self.D).max()), float(self.D[0]), float(self.nu[0]),
                             float(self.j[f]), float(self.dM[f]), float(self.rf[f]), float(self.D[f] - self.D[f - 1]), float(self.rc[f] - self.rc[f - 1]),
                             float(self.cumV[f]/(self.V0[:f].sum()))))
            if a >= a_end:
                break
            self.step(0.5*np.diff(self.rf).min()); n += 1
        self.nsteps = n
        return np.array(hist)


def fit_growth(a, d, q):
    """d = A a^p + B a^q with q given (None: single power).  Returns p."""
    if q is None:
        c = np.polyfit(np.log(a), np.log(np.abs(d)), 1); return float(c[0]), 0.0
    f = lambda x: (x[0]*a**x[1] + x[2]*a**q - d)/np.abs(d).max()
    r = least_squares(f, [d[0]*0.6, 1.0, d[0]*0.4], x_scale=[abs(d[0]), 1, abs(d[0])])
    return float(r.x[1]), float(r.x[2]/d[0])


def homogeneous(inherit, eps, a_end=10.0):
    """uniform universe: the homogeneous mode of the tally when the source has a uniform part eps x 4 pi rho_sched
    (eps = 1: no subtraction at all).  Returns D(t) and the pulse-pair stretch for light emitted at a = 1 and
    received at a = a_end (comoving emitter; clocks tick at f = exp(D), light hops at f^2)."""
    al, be, ga = inherit
    def rhs(t, y):
        nu, D = y; H = 2/(3*t)
        return [-eps*(2/3.0)/t**2 - al*H*nu, nu - ga*H*D]
    t_end = a_end**1.5
    sol = solve_ivp(rhs, [1, 1.6*t_end], [0, 0], rtol=1e-10, atol=1e-14, dense_output=True)
    Dfun = lambda t: sol.sol(t)[1]
    D_end = float(Dfun(t_end)); Dmax = float(np.abs(sol.sol(np.linspace(1, t_end, 2000))[1]).max())
    # two pulses emitted d tau apart on the emitter's clock arrive  (a_a/a_e) f_e/f_a  apart on the receiver's clock
    ratio = math.exp(-D_end)                                         # stretch / creation-only value  (D = 0 at emission)
    numeric = None
    if abs(D_end) < 0.5:                                             # check the formula by tracing an actual pulse pair
        from scipy.optimize import brentq
        def cover(t0, t1):
            return solve_ivp(lambda t, y: [math.exp(2*Dfun(t))/t**(2/3.0)], [t0, t1], [0.0], rtol=1e-11, atol=1e-14).y[0, -1]
        chi_s = cover(1.0, t_end); dtau = 1e-3; t0b = 1.0 + dtau/math.exp(Dfun(1.0))
        t1b = brentq(lambda tt: cover(t0b, tt) - chi_s, t_end, 1.5*t_end, xtol=1e-12, rtol=1e-13)
        c0 = 3*(t_end**(1/3.0) - 1)
        t1c = ((c0/3 + (1 + dtau)**(1/3.0))**3)
        numeric = float((t1b - t_end)*math.exp(Dfun(t_end))/(t1c - t_end))
    return dict(D_end=D_end, D_absmax=Dmax, stretch_over_creation_only=float(ratio), traced_pulse_pair=numeric,
                exponent=float(1 + math.log(ratio)/math.log(a_end)) if ratio < 1e300 else float('inf'))


def main():
    out = {}
    a_end = TH.I3_GROWTH_RANGE
    lin = lambda a: 0.6*a + 0.4*a**-1.5

    # ------------------------------------------------------------------ uniform universe
    say("== uniform universe (homogeneous mode of the tally; light emitted at a = 1, received at a = 10) ==")
    say("   case                                   inheritance                                    | max |D|     D at a=10   | pulse stretch / creation-only  stretch exponent | verdict")
    uni = {}
    for cname, eps in (('rule: source rho - rho_sched', 0.0), ('no subtraction (source = full rho)', 1.0), ('rule, but density 0.1% above schedule', 1e-3)):
        for iname, inh in INHERIT.items():
            h = homogeneous(inh, eps)
            okD = h['D_absmax'] <= TH.I3_TALLY_BOUND; okn = abs(h['exponent'] - 1) <= TH.I3_STRETCH_TOL
            okv = abs(h['stretch_over_creation_only'] - 1) <= TH.I3_STRETCH_VALUE_TOL
            uni[f'{cname} | {iname}'] = dict(h, tally_ok=bool(okD), exponent_ok=bool(okn), value_ok=bool(okv))
            tp = f"{h['traced_pulse_pair']:.5f}" if h['traced_pulse_pair'] is not None else 'light stalls'
            say(f"   {cname:38s} {iname:46s} | {h['D_absmax']:9.3e}  {h['D_end']:+10.3e} | {h['stretch_over_creation_only']:12.5g} (traced: {tp})   {h['exponent']:8.4f}       | "
                f"tally {'bounded' if okD else 'NOT bounded'}, stretch {'PASS' if (okn and okv) else 'FAIL'}")
    out['uniform'] = uni

    # ------------------------------------------------------------------ lump growth
    say(f"\n== lump (compensated, central contrast {TH.I3_DELTA0:g}, sigma = 0.01 c t_i) over a factor {a_end:g} in a ==")
    say("   linear theory for a start at rest: contrast x (0.6 a + 0.4 a^-1.5): factor %.4f at a = 10" % lin(a_end))
    say("   variant / inheritance / reading                                                              | contrast(a=10)/contrast(1)  ratio to linear theory | growing exponent (fit)  expected | verdict")
    runs = []
    for iname, inh in INHERIT.items():
        for rd in ('R1', 'R2'):
            runs.append((f"rule | {iname} | {'pull from current' if rd == 'R1' else 'pull from tally gradient'}", 'ok', inh, rd, -1.5, 1.0))
    runs.append(("double counted | shared current, tally thinned as 1/a (0,2,1) | pull from current", 'dc', (0, 2, 1), 'R1', -2.0, 1.5))
    runs.append(("density-driven creation alone | no tally pull", 'dens', (0, 2, 1), 'R1', None, -1.5))
    runs.append(("no subtraction, infinite uniform universe | (0,2,1) | pull from current", 'full', (0, 2, 1), 'R1', -1.5, 1.0))
    lump = {}; curves = {}
    for name, var, inh, rd, q, pexp in runs:
        t1 = time.time()
        S = Shells(var, inh, rd); h = S.run(a_end)
        a = h[:, 1]; d = h[:, 2]
        if not np.all(np.isfinite(d)) or np.abs(d).max() > 0.5:
            good = np.isfinite(d) & (np.abs(d) < 0.5); a, d = a[good], d[good]
        ratio = d[-1]/d[0]; p, B = fit_growth(a, d, q)
        if var == 'ok' or var == 'full':
            ok = abs(ratio/lin(a[-1]) - 1) <= TH.I3_GROWTH_TOL and abs(p - 1) <= TH.I3_EXP_TOL
            verdict = 'PASS' if ok else 'FAIL'
        else:
            ok = abs(p - pexp) <= TH.I3_ABL_TOL; verdict = 'as predicted' if ok else 'NOT as predicted'
        lump[name] = dict(variant=var, inherit=inh, reading=rd, ratio=float(ratio), ratio_over_linear=float(ratio/lin(a[-1])), exponent=p, expected=pexp,
                          ok=bool(ok), a_reached=float(a[-1]), steps=S.nsteps, Dmax=float(h[:, 3].max()), D_centre_end=float(h[-1, 4]), seconds=time.time() - t1)
        curves[name] = np.stack([a, d])
        say(f"   {name:92s} | {ratio:12.4f}                 {ratio/lin(a[-1]):8.4f}          | {p:8.4f}             {pexp:+.1f}      | {verdict}"
            + (f"   (stopped at a = {a[-1]:.2f})" if a[-1] < a_end*0.999 else '') + (f"   max |D| = {h[:, 3].max():.2e}" if var == 'full' else ''))
    out['lump'] = lump
    np.savez(os.path.join(ROOT, 'results', 'item3_curves.npz'), **{f'c{i}': v for i, v in enumerate(curves.values())}, names=np.array(list(curves.keys())))

    # ------------------------------------------------------------------ bound static mass: does G drift?
    say("\n== a bound body (fixed physical size and mass) while its surroundings grow by a factor 2: strength of its field ==")
    say("   inheritance                                    | pull read from current x r^2/M   pull read from tally gradient x r^2/M   paper prediction for the tally | d G_eff/d ln a (tally), a = 1.5 .. 2     | verdict")
    stat = {}; scurves = {}
    pred = {'copy everything (0,0,0)': 0.0, 'shared current, copied tally (0,2,0)': 2.0, 'shared current, tally thinned as 1/a (0,2,1)': 1.0,
            'current thinned as 1/a, copied tally (0,1,0)': 1.0}
    H0_per_yr = 67.4/3.0857e19*3.156e7
    for iname, inh in INHERIT.items():
        S = Shells('ok', inh, 'R1', static_mass=(1e-9, 0.002), cells_per_sigma=30, nsig=7)
        S.fstar = 60                                      # read well outside the body (10 body radii at the start)
        h = S.run(2.0, record_every=50)
        # at that comoving face: j, enclosed mass, radius and the tally gradient
        gj = -h[:, 6]*h[:, 8]**2/h[:, 7]; gD = (h[:, 9]/h[:, 10])*h[:, 8]**2/h[:, 7]
        ok = abs(gD[-1] - pred[iname]) <= TH.I3_GEFF_TOL and abs(gj[-1] - 1) <= TH.I3_GEFF_TOL
        scurves[iname] = np.stack([h[:, 1], gj, gD])
        sel = h[:, 1] > 1.5
        dG0 = np.polyfit(np.log(h[sel, 1]), gD[sel], 1)[0]                  # dG_eff/dln a over a = 1.5 .. 2 (start-up transient gone)
        stat[iname] = dict(G_current=float(gj[-1]), G_tally=float(gD[-1]), predicted_tally=pred[iname], matches_prediction=bool(ok),
                           dG_dlna_late=float(dG0), Gdot_over_G_per_yr=float(dG0*H0_per_yr), llr_ok=bool(abs(dG0*H0_per_yr) <= TH.I3_LLR_GDOT))
        say(f"   {iname:46s} | {gj[-1]:8.4f}                         {gD[-1]:8.4f}                                {pred[iname]:4.1f}                      | {dG0:+7.3f}                              | "
            f"{'matches the prediction' if ok else 'does NOT match'}; " + ('tally steady' if abs(dG0) < 0.03 else
            'tally drifts by %.1e per year at H0 = 67.4 (lunar ranging allows %.1e)' % (abs(dG0*H0_per_yr), TH.I3_LLR_GDOT)))
    out['static'] = stat
    np.savez(os.path.join(ROOT, 'results', 'item3_static.npz'), **{f's{i}': v for i, v in enumerate(scurves.values())}, names=np.array(list(scurves.keys())))
    out['runtime_s'] = time.time() - T0
    say(f"\nruntime {out['runtime_s']:.0f} s")
    json.dump(out, open(os.path.join(ROOT, 'results', 'item3.json'), 'w'), indent=1)
    open(os.path.join(ROOT, 'results', 'item3.txt'), 'w').write('\n'.join(LINES) + '\n')
    open(os.path.join(ROOT, 'results', 'timing.txt'), 'a').write(f"item3 shells.py {out['runtime_s']:.0f} s\n")


if __name__ == '__main__':
    main()
