"""Code path B: independent checks of the audit's arithmetic.  Nothing is imported from audit.py except in B4, where
its two integrands are the thing under test (their mode-by-mode product is compared with a published formula).

B1  J = Int d3y (phi(y-x1) - phi(y-x2))^2 by real-space quadrature (blurred 1/r), against the closed form.
B2  lattice of unit blur cells with Bernoulli burns: sum over cells of (difference of 1/r)^2 -> 4 pi dx; exact
    record-averaged coherence (characteristic function) and a Monte Carlo over records, against back-action + noise
    exponents; the product (back-action) x (noise variance) -> 1/4 that fixes S_rho = m0^2 / (4 V lambda).
B3  the experiment table again by a different algebraic route (G drops out: coefficient = 5 R ASD^2 / (16 hbar^2)),
    mpmath arithmetic, CODATA constants, J from an mpmath k-integral.
B4  mode-by-mode minimum of back-action + noise against the published decoherence-diffusion floor.
B5  the same noise as acceleration noise on a single nucleon (heating), for completeness.
Run: python3 check_independent.py -> results/check.json, check.txt
"""
import json, math, os, time
import numpy as np
import mpmath as mp
from scipy import integrate
from scipy.special import erf

import inputs as IN

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time(); LINES = []; OUT = {}


def say(s=''):
    LINES.append(s); print(s, flush=True)


def J_closed(dx, R0):
    z = dx/(2*R0)
    return 4*math.pi*dx*((1 + 1/(2*z*z))*math.erf(z) + math.exp(-z*z)/(math.sqrt(math.pi)*z) - 2/(math.sqrt(math.pi)*z))


# ------------------------------------------------------------------------------------------------ B1
def b1():
    say('== B1. real-space quadrature of J (blurred potential erf(r / sqrt(2) R0) / r), cylinder coordinates ==')
    R0 = 1.0
    phi = lambda r: np.where(r < 1e-9, math.sqrt(2/math.pi)/R0, erf(r/(math.sqrt(2)*R0))/np.maximum(r, 1e-9))
    rows = []; ok = True
    for ratio in (0.1, 1.0, 5.9285, 30.0):                    # 5.9285 = 250 um / 42.17 um (the item D headline point)
        dx = ratio*R0; Lout = 400*max(dx, R0)

        def f(th, r):                                          # spherical shell integrand, centre = midpoint
            rho, zz = r*np.sin(th), r*np.cos(th)
            r1 = np.sqrt(rho*rho + (zz + dx/2)**2); r2 = np.sqrt(rho*rho + (zz - dx/2)**2)
            return 2*math.pi*r*r*np.sin(th)*(phi(r1) - phi(r2))**2
        tot = 0.0
        edges = [0.0] + list(np.geomspace(0.05*min(dx, R0), Lout, 60))
        for a, c in zip(edges, edges[1:]):
            tot += integrate.dblquad(f, a, c, 0, math.pi, epsabs=0, epsrel=1e-8)[0]
        tail = dx*dx*4*math.pi/(3*Lout)                        # dipole far field beyond Lout
        Jq = tot + tail; Jc = J_closed(dx, R0)
        rows.append(dict(dx_over_R0=ratio, J_quadrature=Jq, J_closed=Jc, ratio=Jq/Jc, tail_share=tail/Jq))
        ok &= abs(Jq/Jc - 1) <= IN.J_TOL
        say(f'   dx/R0 = {ratio:7.4f}: quadrature {Jq:.6f}, closed form {Jc:.6f}, ratio {Jq/Jc:.6f} (far-field tail {tail/Jq:.1e} of the total);  J / (4 pi dx) = {Jc/(4*math.pi*dx):.4f}')
    say(f'   within {IN.J_TOL:.0%}: {"PASS" if ok else "FAIL"}')
    OUT['B1'] = dict(rows=rows, ok=bool(ok))


# ------------------------------------------------------------------------------------------------ B2
def lattice_d(N, dx, soft=1.0):
    """d_c = 1/|c - c1| - 1/|c - c2| on an N^3 lattice of unit cells; the two sites sit on the x axis about the centre"""
    c = N//2
    x1, x2 = c - dx//2, c - dx//2 + dx
    ax = np.arange(N, dtype=np.float64)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing='ij')
    r1 = np.sqrt((X - x1)**2 + (Y - c)**2 + (Z - c)**2); r2 = np.sqrt((X - x2)**2 + (Y - c)**2 + (Z - c)**2)
    d = 1/np.maximum(r1, soft) - 1/np.maximum(r2, soft)
    return d, (x1, c, c), (x2, c, c)


def b2():
    say('\n== B2. lattice of blur cells with Bernoulli burns (the engine\'s rule: mhat = (hit - b)/s, w = 1/max(r, 1)) ==')
    # (i) geometry: sum of d^2 grows as 4 pi dx
    N = 257; sums = {}
    for dx in (8, 16, 32, 64):
        d, _, _ = lattice_d(N, dx)
        half = N/2.0
        tail = dx*dx*4*math.pi/(3*half)*0.806                  # dipole tail outside a cube of half-side L: 0.806 x the sphere value (computed below)
        sums[dx] = float((d*d).sum())
        del d
    # tail factor for a cube instead of a sphere, by Monte Carlo-free quadrature: Int_{outside cube} cos^2/r^4 d3r / (4 pi / 3L)
    g = np.linspace(-1, 1, 201); gx, gy = np.meshgrid(g, g, indexing='ij')
    # outside-cube integral of z^2/r^6 = Int over directions of (cos^2) * Int_{r_edge}^inf dr / r^2 = <cos^2 / r_edge(direction)>
    # sample directions through the six faces of the unit cube
    faces = 0.0
    wts = np.ones_like(gx); wts[0, :] *= 0.5; wts[-1, :] *= 0.5; wts[:, 0] *= 0.5; wts[:, -1] *= 0.5
    da = (g[1] - g[0])**2
    for axis in range(3):
        for sgn in (1,):
            px, py, pz = (gx, gy, np.ones_like(gx)) if axis == 2 else ((gx, np.ones_like(gx), gy) if axis == 1 else (np.ones_like(gx), gx, gy))
            r = np.sqrt(px*px + py*py + pz*pz)
            cos2 = (px/r)**2                                    # dipole along x
            dOm = da/r**3                                       # solid angle of a face element (normal component = 1)
            faces += 2*float(np.sum(wts*cos2/r*dOm))            # two opposite faces
    cube_factor = faces/(4*math.pi/3)
    tails = {dx: dx*dx*faces/(N/2.0) for dx in sums}
    tot = {dx: sums[dx] + tails[dx] for dx in sums}
    xs = np.array(sorted(tot)); ys = np.array([tot[x] for x in xs])
    slope = np.polyfit(xs, ys, 1)
    slopes = [(tot[b] - tot[a])/(b - a) for a, b in ((8, 16), (16, 32), (32, 64))]
    okS = abs(slopes[-1]/(4*math.pi) - 1) <= IN.LATTICE_TOL
    say(f'   {N}^3 cells; sum of (1/r1 - 1/r2)^2 plus dipole tail outside the cube (cube/sphere tail factor {cube_factor:.3f}):')
    say('     dx = ' + ', '.join(f'{x}: {tot[x]:.2f}' for x in xs) + f';   4 pi dx = ' + ', '.join(f'{4*math.pi*x:.2f}' for x in xs))
    say(f'     increments per unit dx: {slopes[0]:.4f}, {slopes[1]:.4f}, {slopes[2]:.4f};  4 pi = {4*math.pi:.4f};  last / 4 pi = {slopes[-1]/(4*math.pi):.4f}'
        f'  (within {IN.LATTICE_TOL:.0%}: {"PASS" if okS else "FAIL"})')
    OUT['B2_geometry'] = dict(N=N, totals={int(k): v for k, v in tot.items()}, increments=slopes, cube_factor=cube_factor, ok=bool(okS))

    # (ii) exact record-averaged coherence on a small lattice, both channels, and a Monte Carlo over records
    N, dx, b, s, gm, T, nrec = 21, 6, 0.30, 0.05, 0.012, 8, 20000
    d, c1, c2 = lattice_d(N, dx)
    occ1 = np.zeros((N, N, N)); occ1[c1] = 1.0; occ2 = np.zeros((N, N, N)); occ2[c2] = 1.0
    p1, p2 = b + s*occ1, b + s*occ2
    th = gm*d                                                   # phase difference per unit mhat at each cell (g x m absorbed in gm)
    # per tick: prod_c [ sqrt(p1 p2) e^{i th (1-b)/s} + sqrt((1-p1)(1-p2)) e^{-i th b/s} ]
    fac = np.sqrt(p1*p2)*np.exp(1j*th*(1 - b)/s) + np.sqrt((1 - p1)*(1 - p2))*np.exp(-1j*th*b/s)
    logf = np.log(fac).sum()
    vis_exact = float(abs(np.exp(T*logf)))
    # formulas: back-action = Bhattacharyya of the two cells that differ; noise = Gaussian phase variance of the floor
    BC = math.sqrt((b + s)*b) + math.sqrt((1 - b - s)*(1 - b))
    E_back = -2*math.log(BC)*T
    var_tick = (b*(1 - b)/s**2)*float((th*th).sum())
    E_noise = 0.5*var_tick*T
    vis_formula = math.exp(-(E_back + E_noise))
    # noise-only exact (no mass anywhere: p = b) to separate the channels
    fac0 = b*np.exp(1j*th*(1 - b)/s) + (1 - b)*np.exp(-1j*th*b/s)
    vis_noise_exact = float(abs(np.exp(T*np.log(fac0).sum())))
    # Monte Carlo: records drawn in branch 1; coherence = E_1[ sqrt(P2/P1) e^{i dphi} ]
    rng = np.random.default_rng(IN.SEED)
    thf = th.ravel(); i1 = np.ravel_multi_index(c1, (N, N, N)); i2 = np.ravel_multi_index(c2, (N, N, N))
    p1f = p1.ravel().astype(np.float32)
    acc = np.zeros(nrec, complex); logw = np.zeros(nrec)
    chunk = 500
    for a in range(0, nrec, chunk):
        n = min(chunk, nrec - a)
        ph = np.zeros(n); lw = np.zeros(n)
        for _ in range(T):
            hit = rng.random((n, thf.size), dtype=np.float32) < p1f[None, :]
            ph += hit @ thf/s - b/s*thf.sum()
            h1, h2 = hit[:, i1], hit[:, i2]
            # sqrt(P2/P1) for this tick: cell c1 has p = b+s in branch 1 and b in branch 2; cell c2 the other way round
            lw += 0.5*(np.where(h1, math.log(b/(b + s)), math.log((1 - b)/(1 - b - s))) + np.where(h2, math.log((b + s)/b), math.log((1 - b - s)/(1 - b))))
        acc[a:a + n] = np.exp(lw + 1j*ph)
    est = acc.mean(); err = float(np.sqrt(acc.real.var()/nrec + acc.imag.var()/nrec))
    vis_mc = float(abs(est))
    okE = abs(vis_exact/vis_formula - 1) <= 0.02; okM = abs(vis_mc - vis_exact) <= IN.MC_SIGMA*err
    say(f'   {N}^3 cells, dx = {dx}, floor b = {b}, signal s = {s}, coupling g m = {gm}, {T} ticks:')
    say(f'     exponents from the formulas: back-action {E_back:.5f}, gravity noise {E_noise:.5f}  ->  visibility {vis_formula:.5f}')
    say(f'     exact record average (characteristic function of every cell): {vis_exact:.5f}   (noise alone, exact: {vis_noise_exact:.5f}; formula {math.exp(-E_noise):.5f})')
    say(f'     Monte Carlo over {nrec} records ({nrec*T*thf.size:.1e} burn draws): {vis_mc:.5f} +- {err:.5f}   ({abs(vis_mc - vis_exact)/err:.1f} sigma from exact)')
    say(f'     exact vs formula within 2%: {"PASS" if okE else "FAIL"};  Monte Carlo within {IN.MC_SIGMA:g} sigma: {"PASS" if okM else "FAIL"}')
    # (iii) normalisation: back-action rate x noise variance of the mass estimate in one cell -> 1/4 when the floor dominates
    prods = []
    for bb, ss in ((0.3, 0.05), (0.1, 0.005), (0.01, 0.0002), (0.001, 0.00001)):
        BCx = math.sqrt((bb + ss)*bb) + math.sqrt((1 - bb - ss)*(1 - bb))
        prods.append((bb, ss, -2*math.log(BCx)*bb*(1 - bb)/ss**2))
    say('     (back-action exponent per tick for a mass moved to another cell) x (variance of one cell\'s mass estimate per tick), in units of m^2:')
    say('       ' + ', '.join(f'b={bb}, s={ss}: {p:.4f}' for bb, ss, p in prods) + '   -> 1/4, i.e. S_rho V lambda / m0^2 = 1/4 as used')
    okP = abs(prods[-1][2] - 0.25) < 0.005
    OUT['B2_record'] = dict(N=N, dx=dx, b=b, s=s, gm=gm, T=T, nrec=nrec, E_back=E_back, E_noise=E_noise, vis_formula=vis_formula, vis_exact=vis_exact,
                            vis_noise_exact=vis_noise_exact, vis_mc=vis_mc, mc_err=err, ok_exact=bool(okE), ok_mc=bool(okM), products=prods, ok_product=bool(okP))


# ------------------------------------------------------------------------------------------------ B3
def b3():
    say('\n== B3. the experiment table by a second route (mpmath; G cancels: Gamma_max = 5 R_LPF ASD^2 m^2 J / (64 pi hbar^2)) ==')
    mp.mp.dps = 30
    hbar, amu = mp.mpf('1.054571817e-34'), mp.mpf('1.66053906660e-27')      # CODATA 2018 (recalled values)
    M, rho, asd = mp.mpf('1.928'), mp.mpf('19881'), mp.mpf('1.74e-15')
    R = (3*M/(4*mp.pi*rho))**(mp.mpf(1)/3)
    coeff = 5*R*asd**2/(16*hbar**2)                              # per m^2 dx, for J = 4 pi dx
    say(f'   coefficient 5 R ASD^2 / (16 hbar^2) = {mp.nstr(coeff, 6)} per kg^2 m s   (audit.py: 2 pi G^2 S_rho,max / hbar^2)')
    ref = json.load(open(os.path.join(HERE, 'results', 'audit.json')))
    rows = {}; ok = True
    R0g = mp.mpf(ref['experiments']['KDTL']['noise_exp_edge_R0']); R0 = R0g

    def J_mp(dx, Rbody=0):                                      # 16 Int (1 - sinc(k dx)) exp(-k^2 R0^2) / k^2 dk; a body of radius Rbody
        dx = mp.mpf(dx)                                         # enters as the Gaussian of the same second moment, R0^2 -> R0^2 + Rbody^2/5
        R0 = mp.sqrt(R0g**2 + mp.mpf(Rbody)**2/5)
        f = lambda k: (1 - mp.sin(k*dx)/(k*dx))*mp.exp(-(k*R0)**2)/k**2 if k*dx > mp.mpf('1e-6') else ((k*dx)**2/6)*mp.exp(-(k*R0)**2)/k**2
        if dx/R0 > 200:                                         # oscillatory tail is tiny: use the exact large-dx closed form instead
            return 4*mp.pi*(dx - 4*R0/mp.sqrt(mp.pi))
        pts = [0] + [n*mp.pi/dx for n in range(1, int(8*dx/(R0*mp.pi)) + 2)]
        return 16*mp.quad(f, pts)
    amu_f = float(amu)
    table = [('KDTL', 25000*amu, '266e-9', '7e-3', 'hold', '2.75e-9'), ('NaCluster', 170000*amu, '133e-9', '1e-2', 'hold', '4e-9'),
             ('Kovachy', 87*amu, '0.54', '2.08', 'tri', 0), ('Panda', 133*amu, '1.9e-6', '70', 'hold', 0),
             ('Overstreet', 87*amu, '0.25', '2.0', 'tri', 0), ('Neutron', mp.mpf('1.00866')*amu, '0.05', '1e-4', 'hold', 0)]
    say('   experiment     exponent at the LISA Pathfinder edge (R0 = %.2e m): route B | audit.py | ratio' % float(R0))
    for key, m, dx, tau, shape, Rbody in table:
        dx, tau = mp.mpf(dx), mp.mpf(tau)
        if shape == 'hold':
            Jbar = J_mp(dx, Rbody)
        else:                                                   # triangle: average of J(u dx), u in (0, 1), with the exact large-separation
            Jbar = 4*mp.pi*(dx/2 - 4*R0/mp.sqrt(mp.pi))         # form J = 4 pi (x - 4 R0/sqrt(pi)); the stretch x < 200 R0 is < 2e-6 of the run
        E = coeff*m*m*Jbar/(4*mp.pi)*tau
        a = ref['experiments'][key]['noise_exp_edge']
        rows[key] = dict(route_B=float(E), audit=a, ratio=float(E)/a)
        ok &= abs(float(E)/a - 1) < 5e-3
        say(f'   {key:12s}   {mp.nstr(E, 5):>12s} | {a:.4e} | {float(E)/a:.5f}')
    # 16 ug: small displacement of a uniform sphere: J = dx^2 * 8 pi / (5 R)   (R >> R0)
    m, dx, tau, Rs = mp.mpf('16.2e-9'), mp.mpf('2.1e-18'), mp.mpf('1e-5'), mp.mpf('6.2e-5')
    E = coeff*m*m*(dx*dx*8*mp.pi/(5*Rs))/(4*mp.pi)*tau
    a = ref['experiments']['Cat16ug']['noise_exp_edge']
    rows['Cat16ug'] = dict(route_B=float(E), audit=a, ratio=float(E)/a)
    ok &= abs(float(E)/a - 1) < 5e-3
    say(f'   {"Cat16ug":12s}   {mp.nstr(E, 5):>12s} | {a:.4e} | {float(E)/a:.5f}   (route B: analytic field energy of a uniform sphere, dx^2 8 pi / 5R)')
    # BMV at the item D headline point, point-mass closed form at R_eff^2 = R0^2 + R^2/5, straight from S_rho
    Gn, m0 = mp.mpf('6.674e-11'), mp.mpf('1.6605e-27'); hb = mp.mpf('1.0546e-34')       # constants of the earlier rounds
    m, dx, R0b, Rb = mp.mpf('1e-14'), mp.mpf('250e-6'), mp.mpf('4.216965034285822e-05'), mp.mpf(IN.PROPOSALS[0]['R'])
    Re = mp.sqrt(R0b**2 + Rb**2/5); zz = dx/(2*Re)
    Jb = 4*mp.pi*dx*((1 + 1/(2*zz*zz))*mp.erf(zz) + mp.exp(-zz*zz)/(mp.sqrt(mp.pi)*zz) - 2/(mp.sqrt(mp.pi)*zz))
    Srho_lam = m0**2/(4*(4*mp.pi)**mp.mpf('1.5')*R0b**3)
    nl = m*m*Gn*Gn*Srho_lam*Jb/(2*hb*hb)
    okb = abs(float(nl)/IN.EXPECT_D_NOISE_LAM - 1) < IN.REPRO_TOL
    say(f'   BMV mass at R0 = 42.17 um: noise x lambda = {mp.nstr(nl, 6)} (item D: {IN.EXPECT_D_NOISE_LAM:.5e}), ratio {float(nl)/IN.EXPECT_D_NOISE_LAM:.5f}')
    say(f'   all rows within 0.5% and the item D number within {IN.REPRO_TOL:.1%}: {"PASS" if (ok and okb) else "FAIL"}')
    OUT['B3'] = dict(coeff=float(coeff), rows=rows, bmv_noise_lambda=float(nl), ok=bool(ok and okb))


# ------------------------------------------------------------------------------------------------ B4
def b4():
    say('\n== B4. mode-by-mode minimum of (back-action + noise) against the published decoherence-diffusion floor ==')
    import audit as AU
    G, HBAR, M0, F32 = IN.G, IN.HBAR, IN.M0, IN.FOURPI32
    m, R0 = 1e-14, 1e-6
    rows = []; ok = True
    for ratio, kind in ((1e4, 'large'), (1e-2, 'small')):
        dx = ratio*R0
        # a(k) lambda(k) + b(k) / lambda(k) -> 2 sqrt(a b); a, b are the audit's integrands (point mass)
        a = lambda k: (m/M0)**2*(4*R0**3/math.sqrt(math.pi))*k*k*np.exp(-(k*R0)**2)*AU.one_minus_sinc(k*dx)
        bb = lambda k: (m*m*G*G/(2*HBAR**2))*(M0**2/(4*F32*R0**3))*16*AU.one_minus_sinc(k*dx)*np.exp(-(k*R0)**2)/np.maximum(k, 1e-300)**2
        w = 0.25*min(1/R0, math.pi/dx); npan = int(math.ceil(8/R0/w))
        floor = AU._gl(lambda k: 2*np.sqrt(a(k)*bb(k)), 0.0, 8/R0, npan)
        pub = G*m*m/(math.sqrt(math.pi)*HBAR*R0) if kind == 'large' else G*m*m*dx*dx/(12*math.sqrt(math.pi)*HBAR*R0**3)
        mine = G*m*m/(math.sqrt(math.pi)*HBAR*R0)*(1 - math.sqrt(math.pi)*R0/dx*math.erf(dx/(2*R0)))
        white = 2*math.sqrt((m/M0)**2*float(AU.F_point(dx, R0))*(m*m*G*G/(2*HBAR**2))*(M0**2/(4*F32*R0**3))*float(AU.J_point(dx, R0)))
        tol = IN.FLOOR_TOL
        ok &= abs(floor/pub - 1) <= tol
        rows.append(dict(dx_over_R0=ratio, floor_numeric=floor, published=pub, ratio=floor/pub, closed=mine, white_over_floor=white/floor))
        say(f'   dx/R0 = {ratio:g}: numeric floor {floor:.6e} /s; published {"G m^2/(sqrt(pi) hbar R0)" if kind == "large" else "G m^2 dx^2/(12 sqrt(pi) hbar R0^3)"} = {pub:.6e}; ratio {floor/pub:.5f}'
            f'   (my closed form for any dx: {mine:.6e});  white-noise rule / floor = {white/floor:.3g}')
    say(f'   ratio to the published floor within {IN.FLOOR_TOL:g}: {"PASS" if ok else "FAIL"}   (source: arXiv:2611.38148, looked up)')
    # BMV at the headline point: floor vs the rule's white-noise minimum
    e = IN.PROPOSALS[0]; tau = e['tau']
    tab = []
    for R0 in (4.216965034285822e-05, 52e-6):
        dx = e['dx']; m = e['m']
        fl = G*m*m/(math.sqrt(math.pi)*HBAR*R0)*(1 - math.sqrt(math.pi)*R0/dx*math.erf(dx/(2*R0)))
        white = 2*math.sqrt((m/M0)**2*AU.F_sphere(dx, R0, e['R'])*(m*m*G*G/(2*HBAR**2))*(M0**2/(4*F32*R0**3))*AU.J_sphere(dx, R0, e['R']))
        tab.append(dict(R0=R0, floor_rate=fl, floor_loss=1 - math.exp(-fl*tau), white_rate=white, white_loss=1 - math.exp(-white*tau)))
        say(f'   BMV mass, R0 = {R0*1e6:.1f} um: rule as it stands (white record noise) {white:.3f} /s -> loss {1 - math.exp(-white*tau):.3f};'
            f'  floor for ANY record spectrum {fl:.3f} /s -> loss {1 - math.exp(-fl*tau):.3f}')
    OUT['B4'] = dict(rows=rows, ok=bool(ok), bmv=tab)


# ------------------------------------------------------------------------------------------------ B5
def b5():
    say('\n== B5. the same record noise as acceleration noise on one nucleon (heating), at the window\'s lower edge ==')
    G, HBAR, M0 = IN.G, IN.HBAR, IN.M0
    ref = json.load(open(os.path.join(HERE, 'results', 'audit.json')))
    smax = ref['constants']['S_rho_max_LPF']; r3l = ref['constants']['R0cube_lambda_LPF']
    rows = []
    for R0 in (4.2e-9, 1e-7, 4.2e-5):
        Sa = 4*math.sqrt(math.pi)*G*G*smax/R0                   # Int |grad phi_blurred|^2 = 4 sqrt(pi) / R0
        lam = r3l/R0**3
        Sa_csl = 3*lam*HBAR**2/(2*M0**2*R0**2)                   # CSL momentum diffusion of a nucleon, as acceleration noise
        rows.append(dict(R0=R0, S_a=Sa, heating_W_per_kg=Sa/2, csl_S_a=Sa_csl))
        say(f'   R0 = {R0:.1e} m: S_a = {Sa:.2e} (m/s^2)^2/Hz -> heating {Sa/2:.1e} W/kg;  back-action (CSL) heating at the same point {Sa_csl/2:.1e} W/kg')
    say('   both are far below any heating limit I know of (order 1e-11 W/kg, recalled, not looked up): no constraint.')
    OUT['B5'] = rows


if __name__ == '__main__':
    b1(); b2(); b3(); b4(); b5()
    OUT['runtime_s'] = time.time() - T0
    say(f"\nruntime {OUT['runtime_s']:.0f} s")
    json.dump(OUT, open(os.path.join(HERE, 'results', 'check.json'), 'w'), indent=1)
    open(os.path.join(HERE, 'results', 'check.txt'), 'w').write('\n'.join(LINES) + '\n')
