"""Audit of sim_edge2 item D (clock coupling to the record-fed tally): does the gravity noise of the vacuum-floor
record, acting on matter-wave phases, close the surviving regime-G (R0, lambda) window?

Code path A: closed forms plus composite Gauss-Legendre k-integrals written here (no code shared with
sim_edge2/itemD/run_d.py, which used scipy.quad).  check_independent.py is code path B.
Run: python3 audit.py -> results/audit.json, audit.txt, audit_map.npz
"""
import json, math, os, time
import numpy as np
from scipy.special import erf

import inputs as IN
from inputs import G, HBAR, M0, FOURPI32

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time(); LINES = []


def say(s=''):
    LINES.append(s); print(s, flush=True)


# ------------------------------------------------------------------------------------------------ formulas
def h(z):
    """J_point = 4 pi dx h(dx / 2 R0).  Series below z = 0.05 (the closed form cancels there)."""
    z = np.asarray(z, float)
    zs = np.maximum(z, 0.05)
    big = (1 + 1/(2*zs*zs))*erf(zs) + np.exp(-zs*zs)/(math.sqrt(math.pi)*zs) - 2/(math.sqrt(math.pi)*zs)
    small = (2/math.sqrt(math.pi))*(z/3 - z**3/30 + z**5/420)
    return np.where(z < 0.05, small, big)


def J_point(dx, R0):
    """Int d3y (phi(y-x1) - phi(y-x2))^2 for phi = (1/r) blurred by a Gaussian of length R0 (spectrum exp(-k^2 R0^2))."""
    return 4*math.pi*dx*h(dx/(2*R0))


def F_point(dx, R0):
    """CSL geometry factor of a point mass: back-action rate = lambda (m/m0)^2 F."""
    return -np.expm1(-dx*dx/(4*R0*R0))


def one_minus_sinc(x):
    x = np.asarray(x, float)
    xs = np.where(np.abs(x) < 1e-2, 1.0, x)
    return np.where(np.abs(x) < 1e-2, x*x/6 - x**4/120, 1 - np.sin(xs)/xs)


def fs2(x):
    """square of the uniform-sphere form factor 3 (sin x - x cos x) / x^3"""
    x = np.asarray(x, float)
    xs = np.where(x < 1e-2, 1.0, x)
    return np.where(x < 1e-2, (1 - x*x/10)**2, (3*(np.sin(xs) - xs*np.cos(xs))/xs**3)**2)


_GLX, _GLW = np.polynomial.legendre.leggauss(8)


def _gl(f, a, b, npan):
    """composite 8-point Gauss-Legendre on [a, b] with npan equal panels (vectorised in chunks)"""
    tot = 0.0
    edges = np.linspace(a, b, npan + 1)
    for i in range(0, npan, 200000):
        lo, hi = edges[i:i + 200000], edges[i + 1:i + 200001]
        n = min(len(lo), len(hi)); lo, hi = lo[:n], hi[:n]
        mid, half = (lo + hi)/2, (hi - lo)/2
        k = mid[:, None] + half[:, None]*_GLX[None, :]
        tot += float(np.sum(f(k)*_GLW[None, :]*half[:, None]))
    return tot


def _kint(g, dx, R, R0, tail):
    """Int_0^inf g(k) fs2(kR) exp(-k^2 R0^2) (1 - sinc(k dx)) dk.  Main part by panels that resolve every oscillation;
    beyond k R = 60 the form factor is replaced by its exact oscillation average 9 (1 + x^2) / (2 x^6) (tail=True) or
    dropped (tail=False, when the integrand has fallen by > 1e-7)."""
    kmax = 8.0/R0
    kcut = min(kmax, 60.0/R) if R > 0 else kmax
    scales = [1.0/R0, math.pi/max(dx, 1e-300)]
    if R > 0:
        scales.append(math.pi/R)
    w = 0.25*min(scales)
    npan = max(64, int(math.ceil(kcut/w)))
    if npan > 6_000_000:
        raise RuntimeError(f'too many panels ({npan}) for dx={dx}, R={R}, R0={R0}')
    f = lambda k: g(k)*(fs2(k*R) if R > 0 else 1.0)*np.exp(-(k*R0)**2)*one_minus_sinc(k*dx)
    tot = _gl(f, 0.0, kcut, npan)
    if tail and R > 0 and kcut < kmax:
        ft = lambda lk: (lambda k: g(k)*9*(1 + (k*R)**2)/(2*(k*R)**6)*np.exp(-(k*R0)**2)*one_minus_sinc(k*dx)*k)(np.exp(lk))
        tot += _gl(ft, math.log(kcut), math.log(kmax), 4000)
    return tot


def J_sphere(dx, R0, R):
    """same integral as J_point for a uniform sphere of radius R"""
    if R <= 0:
        return float(J_point(dx, R0))
    return 16*_kint(lambda k: 1/np.maximum(k, 1e-300)**2, dx, R, R0, tail=False)


def F_sphere(dx, R0, R):
    if R <= 0:
        return float(F_point(dx, R0))
    return 4*R0**3/math.sqrt(math.pi)*_kint(lambda k: k*k, dx, R, R0, tail=True)


def S_rho(R0, lam):
    """two-sided variance rate of the record's mass-density estimate, kg^2 s / m^3 (regime G, floor dominated)"""
    return M0**2/(4*FOURPI32*R0**3*lam)


KCONST = G*G*M0*M0/(16*math.sqrt(math.pi)*HBAR**2)      # Gamma_noise = KCONST m^2 dx h / (R0^3 lambda)


def shape_avg(fn, dx, shape, n=400):
    """time average of fn(separation) over the run"""
    if shape == 'hold':
        return float(fn(dx))
    u = (np.arange(n) + 0.5)/n                               # 'tri': separation u*dx, u uniform on (0, 1)
    return float(np.mean([fn(x) for x in u*dx]))


def geometry(e, R0):
    """(Jbar, Fbar): time-averaged noise and back-action geometry of experiment e at blur length R0"""
    R = e['R']
    if R <= 0:
        return shape_avg(lambda x: J_point(x, R0), e['dx'], e['shape']), shape_avg(lambda x: F_point(x, R0), e['dx'], e['shape'])
    return (shape_avg(lambda x: J_sphere(x, R0, R), e['dx'], e['shape'], n=24),
            shape_avg(lambda x: F_sphere(x, R0, R), e['dx'], e['shape'], n=24))


def main():
    out = {}
    z = np.load(os.path.join(HERE, '..', 'sim_edge', 'results', 'item1_map.npz'))
    lR, lL = z['lR'], z['G_lr']; left = z['G_left'] > 0; inD = z['G_inD'] > 0
    dA = (lR[1] - lR[0])*(lL[1] - lL[0])
    lam = 10.0**lL

    # ------------------------------------------------------------------------------------ 0. formula and constants
    say('== 0. formula ==')
    say('   phase difference of the two branches: d(phi)/dt = m (Phi(x1) - Phi(x2)) / hbar, Phi = Newtonian potential of the record')
    say('   record noise (regime G): white, S_rho = m0^2 / (4 (4 pi)^1.5 R0^3 lambda)   [kg^2 s / m^3, two-sided]')
    say('   Gamma_noise = m^2 G^2 S_rho J / (2 hbar^2),  J = 4 pi dx h(dx/2R0) for a point mass')
    say('               = G^2 m0^2 m^2 dx h / (16 sqrt(pi) hbar^2 R0^3 lambda);   h -> 1 (dx >> R0), h -> dx / (3 sqrt(pi) R0) (dx << R0)')
    say('   visibility = exp(-Int (Gamma_noise + Gamma_back) dt),  Gamma_back = lambda (m/m0)^2 F,  F = 1 - exp(-dx^2/4R0^2) for a point mass')
    say(f'   G^2 m0^2 / (16 sqrt(pi) hbar^2) = {KCONST:.4e} m^2 / (kg^2 s^2)   [sim_edge2 thresholds: pi G^2 m0^2 / (2 (4 pi)^1.5 hbar^2) = '
        f'{math.pi*G*G*M0*M0/(2*FOURPI32*HBAR**2):.4e}]')
    # LISA Pathfinder ceiling on the same S_rho (the window's lower edge), recomputed here
    L = (IN.LPF['M']/IN.LPF['RHO'])**(1/3.0); Rlpf = L*(3/(4*math.pi))**(1/3.0)
    sig2 = IN.LPF['ASD']**2/4
    srho_max = sig2*5*Rlpf/(8*math.pi*G*G)
    coeff = 2*math.pi*G*G*srho_max/HBAR**2
    r3lam_lpf = M0**2/(4*FOURPI32*srho_max)
    lo_here = np.log10(r3lam_lpf) - 3*lR
    selR = lR <= math.log10(52e-6) + 1e-9                        # item 1 holds G_lo constant beyond the R0 edge
    dev = float(np.max(np.abs(lo_here - z['G_lo'])[selR]))
    say(f'   LISA Pathfinder (sphere R = {Rlpf*1e3:.2f} mm, per-mass sigma^2 = {sig2:.3e}): S_rho <= {srho_max:.3e} kg^2 s/m^3, i.e. R0^3 lambda >= {r3lam_lpf:.3e} m^3/s')
    say(f'   this is the lower edge of the window: max |log10 difference| from sim_edge item1_map G_lo = {dev:.2e}')
    say(f'   so anywhere in the window Gamma_noise <= {coeff:.3e} x m^2 [kg^2] x dx [m] x h   per second')
    ok0 = (1/IN.EXPECT_TOL_FACTOR <= srho_max/IN.EXPECT_SRHO_MAX <= IN.EXPECT_TOL_FACTOR) and (1/IN.EXPECT_TOL_FACTOR <= coeff/IN.EXPECT_COEFF <= IN.EXPECT_TOL_FACTOR)
    say(f'   paper estimates (S_rho <= {IN.EXPECT_SRHO_MAX:g}, coefficient {IN.EXPECT_COEFF:g}) within x{IN.EXPECT_TOL_FACTOR:g}: {"yes" if ok0 else "NO"}')
    out['constants'] = dict(K=KCONST, S_rho_max_LPF=srho_max, coeff_max=coeff, R0cube_lambda_LPF=r3lam_lpf, lower_edge_dev_log10=dev, paper_ok=bool(ok0))

    # ------------------------------------------------------------------------------------ 1. experiments
    say('\n== 1. experiments that already saw coherence ==')
    rows_in_win = np.nonzero(left.any(axis=1))[0]
    say(f'   surviving window (sim_edge item 1): R0 = {10**lR[rows_in_win[0]]:.2e} .. {10**lR[rows_in_win[-1]]:.2e} m, area {left.sum()*dA:.1f} square decades'
        f' (Plan D window on this grid: {inD.sum()*dA:.1f})')
    say('   exponent = Gamma x time; "allowed" = largest exponent compatible with what was seen')
    say('   experiment                                         | m [kg]    dx [m]    time [s] | allowed | noise exponent at the window\'s lower edge: largest (at R0) | decades short | '
        'lower limit on R0^3 lambda [m^3/s] (LPF: %.2e) | largest total exponent in the window (at R0, lambda)' % r3lam_lpf)
    exps = {}
    new_noise = np.zeros(left.shape, bool); new_total = np.zeros(left.shape, bool)
    geo = {}
    for e in IN.EXPERIMENTS + IN.PROPOSALS:
        Jb = np.full(len(lR), np.nan); Fb = np.full(len(lR), np.nan)
        for i in range(len(lR)):
            if not inD[i].any():
                continue                                      # outside the Plan D window altogether
            Jb[i], Fb[i] = geometry(e, 10.0**lR[i])
        geo[e['key']] = (Jb, Fb)
    for e in IN.EXPERIMENTS + IN.PROPOSALS:
        Jb, Fb = geo[e['key']]
        m, tau = e['m'], e['tau']
        r0 = 10.0**lR
        # noise and back-action exponents on the grid
        En = (m*m*G*G/(2*HBAR**2))*(M0**2/(4*FOURPI32*r0[:, None]**3*lam[None, :]))*Jb[:, None]*tau
        Eb = lam[None, :]*(m/M0)**2*Fb[:, None]*tau
        # largest noise exponent in the surviving window = at its lower edge
        En_in = np.where(left, En, np.nan); Et_in = np.where(left, En + Eb, np.nan)
        kn = np.unravel_index(np.nanargmax(En_in), En.shape); kt = np.unravel_index(np.nanargmax(Et_in), En.shape)
        # continuous version at the exact LPF edge: exponent = m^2 G^2 S_max J tau / (2 hbar^2), largest over R0 in the window
        edge = (m*m*G*G*srho_max/(2*HBAR**2))*Jb*tau
        ie = rows_in_win[int(np.nanargmax(edge[rows_in_win]))]
        # lower limit on R0^3 lambda from this experiment (dx >> R0 form uses the largest J in the window)
        r3lam_x = (m*m*G*G*M0**2/(8*FOURPI32*HBAR**2))*Jb[ie]*tau/e['crit']
        lmin_line = np.log10((m*m*G*G*M0**2/(8*FOURPI32*HBAR**2))*Jb*tau/e['crit']) - 3*lR       # log10 lambda_min(R0)
        lmax_line = np.log10(e['crit']/np.maximum((m/M0)**2*Fb*tau, 1e-300))                       # log10 lambda_max(R0) from back-action
        ex_noise = left & (En > e['crit']); ex_total = left & (En + Eb > e['crit'])
        done = e in IN.EXPERIMENTS
        if done:
            new_noise |= ex_noise; new_total |= ex_total
        row = dict(name=e['name'], m=m, dx=e['dx'], tau=tau, shape=e['shape'], crit=e['crit'], m2_dx_tau=m*m*e['dx']*tau*(0.5 if e['shape'] == 'tri' else 1.0),
                   noise_exp_edge=float(edge[ie]), noise_exp_edge_R0=float(r0[ie]), decades_short=float(math.log10(e['crit']/edge[ie])),
                   noise_exp_grid_max=float(En_in[kn]), R0cube_lambda_min=float(r3lam_x), decades_below_LPF=float(math.log10(r3lam_lpf/r3lam_x)),
                   total_exp_max=float(Et_in[kt]), total_at=(float(r0[kt[0]]), float(lam[kt[1]])),
                   cells_removed_noise=int(ex_noise.sum()), cells_removed_total=int(ex_total.sum()),
                   area_removed_noise=float(ex_noise.sum()*dA), area_removed_total=float(ex_total.sum()*dA),
                   lmin_line=lmin_line.tolist(), lmax_line=lmax_line.tolist(), done=done, status=e['status'], src=e['src'])
        exps[e['key']] = row
        if done:
            say(f"   {e['name']:50s} | {m:8.2e}  {e['dx']:8.2e}  {tau:7.1e}  | {e['crit']:7.3g} | {edge[ie]:9.2e} ({r0[ie]:.1e} m)"
                f"                                 | {row['decades_short']:6.1f}        | {r3lam_x:9.2e} ({row['decades_below_LPF']:.1f} decades below LPF)"
                f"              | {Et_in[kt]:9.2e} ({r0[kt[0]]:.1e} m, {lam[kt[1]]:.1e} /s)")
    out['experiments'] = exps
    worst = max((k for k in exps if exps[k]['done']), key=lambda k: exps[k]['noise_exp_edge']/exps[k]['crit'])
    wv = exps[worst]['noise_exp_edge']
    okw = worst == IN.EXPECT_WORST_DONE[0] and 1/IN.EXPECT_TOL_FACTOR <= wv/IN.EXPECT_WORST_DONE[1] <= IN.EXPECT_TOL_FACTOR
    say(f"   closest to binding through the new channel: {exps[worst]['name']}: exponent {wv:.2e} against {exps[worst]['crit']:.3g} allowed, "
        f"{exps[worst]['decades_short']:.1f} decades short.   Paper estimate ({IN.EXPECT_WORST_DONE[0]}, {IN.EXPECT_WORST_DONE[1]:g}) within x{IN.EXPECT_TOL_FACTOR:g}: {'yes' if okw else 'NO'}")
    kv = exps['Kovachy']['noise_exp_edge']
    say(f"   (the paper estimate named Kovachy: its exponent is {kv:.2e}, estimate {IN.EXPECT_WORST_DONE[1]:g}, ratio {kv/IN.EXPECT_WORST_DONE[1]:.2f}; "
        f"measured against what each run allows, the phase-resolved Overstreet row is closer because its allowance is {exps['Overstreet']['crit']:.3g}, not ~1)")
    out['kovachy_vs_estimate'] = kv/IN.EXPECT_WORST_DONE[1]
    say('   notes: (a) in a fountain every atom of the cloud sees the same potential difference, so this noise moves the fringe phase from')
    say('          shot to shot rather than lowering single-shot contrast; counting it against contrast (Kovachy, Panda) over-states the limit.')
    say('          The phase-resolved row (Overstreet) is the direct probe.  (b) 16 ug row: rigid-sphere over-estimate.')
    out['worst_done'] = dict(key=worst, exponent=wv, paper_ok=bool(okw))

    # ------------------------------------------------------------------------------------ 2. the redrawn window
    say('\n== 2. regime-G window with the dephasing channel added ==')
    area0 = float(left.sum()*dA)
    a_noise = float((left & ~new_noise).sum()*dA); a_tot = float((left & ~new_total).sum()*dA)
    say(f'   area before: {area0:.1f} square decades;  after adding gravity-noise dephasing of every experiment in section 1: {a_noise:.1f};'
        f'  after noise + back-action together: {a_tot:.1f}')
    for k, r in exps.items():
        if r['done'] and (r['cells_removed_noise'] or r['cells_removed_total']):
            say(f"     {r['name']}: removes {r['area_removed_noise']:.2f} (noise), {r['area_removed_total']:.2f} (noise + back-action) square decades")
    okA = abs(a_noise - IN.EXPECT_AREA_LEFT) <= 0.05 and (area0 - a_noise) <= IN.EXPECT_AREA_REMOVED_MAX
    say(f'   pre-registered expectation (area stays {IN.EXPECT_AREA_LEFT}, nothing removed by the new channel): {"holds" if okA else "does NOT hold"}')
    say(f'   VERDICT: the window is {"NOT closed" if a_noise > 0 else "CLOSED"} by this channel.  The same record noise is already capped by LISA Pathfinder (lower edge);')
    say(f'            matter-wave experiments done so far are {min(r["decades_below_LPF"] for r in exps.values() if r["done"]):.1f} decades or more weaker than that cap.')
    left_new = left & ~new_total
    out['window'] = dict(area_before=area0, area_after_noise=a_noise, area_after_total=a_tot, expectation_holds=bool(okA), closed=bool(a_noise <= 0))

    # ------------------------------------------------------------------------------------ 3. reproduction of item D and proposals
    say('\n== 3. sim_edge2 item D reproduced by this code path; what a positive result would do ==')
    e = IN.PROPOSALS[0]; Jb, Fb = geo['BMV']; m, tau = e['m'], e['tau']; r0 = 10.0**lR
    A1 = (m/M0)**2*Fb                                           # back-action per lambda
    B1 = (m*m*G*G/(2*HBAR**2))*(M0**2/(4*FOURPI32*r0**3))*Jb    # noise times lambda
    loss = np.where(left, 1 - np.exp(-(A1[:, None]*lam[None, :] + B1[:, None]/lam[None, :])*tau), np.nan)
    k = np.unravel_index(np.nanargmin(loss), loss.shape)
    i42 = int(np.argmin(np.abs(lR - math.log10(4.216965034285822e-05))))
    rep1 = B1[i42]/IN.EXPECT_D_NOISE_LAM - 1; rep2 = float(loss[k]) - IN.EXPECT_D_LOSS
    dmap = np.load(os.path.join(HERE, '..', 'sim_edge2', 'results', 'itemD_map.npz'))
    dmax = float(np.nanmax(np.abs(loss - dmap['loss_own'])))
    okR = abs(rep1) <= IN.REPRO_TOL and abs(rep2) <= IN.REPRO_TOL and dmax <= IN.REPRO_TOL
    say(f'   BMV mass, R0 = {r0[i42]:.3e} m: noise x lambda = {B1[i42]:.4e} (item D: {IN.EXPECT_D_NOISE_LAM:.4e}, ratio - 1 = {rep1:+.1e});'
        f' back-action / lambda = {A1[i42]:.4e} (item D: 3.6258e+25)')
    say(f'   smallest loss in the window: {loss[k]:.4f} at R0 = {r0[k[0]]:.2e} m, lambda = {lam[k[1]]:.1e} /s (item D: {IN.EXPECT_D_LOSS:.4f});'
        f' largest |difference| from item D\'s loss map over the whole window: {dmax:.1e}  -> {"REPRODUCED" if okR else "NOT reproduced"}')
    gmin = 2*np.sqrt(A1*B1); lopt = np.sqrt(B1/A1)
    say('   R0 [m]     smallest rate at any lambda [1/s]   loss after 2.5 s   optimum lambda [1/s]   (inside the window?)')
    tabB = []
    for r0t in (1e-8, 1e-7, 1e-6, 1e-5, 4.216965034285822e-05):
        i = int(np.argmin(np.abs(lR - math.log10(r0t))))
        idx = np.nonzero(left[i])[0]
        inside = bool(len(idx) and lam[idx[0]] <= lopt[i] <= lam[idx[-1]])
        tabB.append(dict(R0=float(r0[i]), rate_min=float(gmin[i]), loss=float(1 - math.exp(-gmin[i]*tau)), lam_opt=float(lopt[i]), inside=inside))
        say(f'   {r0[i]:8.2e}   {gmin[i]:10.3g}                          {1 - math.exp(-gmin[i]*tau):.4f}             {lopt[i]:.2e}              {"yes" if inside else "no"}')
    # exact upper end of the blur length used as the window's edge (52 um), not the grid point below it
    R52 = 52e-6
    J52, F52 = J_sphere(e['dx'], R52, e['R']), F_sphere(e['dx'], R52, e['R'])
    g52 = 2*math.sqrt((m/M0)**2*F52*(m*m*G*G/(2*HBAR**2))*(M0**2/(4*FOURPI32*R52**3))*J52)
    say(f'   at the window\'s nominal upper end R0 = 52 um (the grid stops at 42 um): smallest rate {g52:.3f} /s, loss {1 - math.exp(-g52*tau):.3f}'
        f'   <- the headline 0.942 depends on where the R0 edge is put (rate ~ R0^-1.5)')
    for key in ('BMV', 'MAQRO'):
        r = exps[key]
        Jb2, Fb2 = geo[key]; mm, tt = IN.PROPOSALS[0 if key == 'BMV' else 1]['m'], IN.PROPOSALS[0 if key == 'BMV' else 1]['tau']
        A2 = (mm/M0)**2*Fb2; B2 = (mm*mm*G*G/(2*HBAR**2))*(M0**2/(4*FOURPI32*r0**3))*Jb2
        gm = 2*np.sqrt(A2*B2)*tt
        gm_in = gm[rows_in_win]
        r['min_exponent_any_lambda'] = dict(smallest=float(np.nanmin(gm_in)), largest=float(np.nanmax(gm_in)))
        would = left & ((A2[:, None]*lam[None, :] + B2[:, None]/lam[None, :])*tt <= 1.0)
        would_n = left & ((B2[:, None]/lam[None, :])*tt <= 1.0); would_b = left & ((A2[:, None]*lam[None, :])*tt <= 1.0)
        r['area_left_if_seen'] = float(would.sum()*dA); r['area_left_if_seen_noise_only'] = float(would_n.sum()*dA)
        r['area_left_if_seen_backaction_only'] = float(would_b.sum()*dA)
        say(f"   if coherence (exponent <= 1) were SEEN for {r['name']}: window left = {would.sum()*dA:.1f} of {area0:.1f} square decades"
            f" (noise channel alone would leave {would_n.sum()*dA:.1f}, back-action alone {would_b.sum()*dA:.1f}; smallest possible exponent over the window {np.nanmin(gm_in):.3g})")
    say('   BMV mass beyond the R0 edge used for the window (NOT inside the window; shown because the edge is a proxy):')
    ext = []
    for R0x in (52e-6, 1e-4, 3e-4, 1.7e-3):
        Jx, Fx = J_sphere(e['dx'], R0x, e['R']), F_sphere(e['dx'], R0x, e['R'])
        gx = 2*math.sqrt((m/M0)**2*Fx*(m*m*G*G/(2*HBAR**2))*(M0**2/(4*FOURPI32*R0x**3))*Jx)
        ext.append(dict(R0=R0x, rate_min=gx, loss=1 - math.exp(-gx*tau)))
        say(f'     R0 = {R0x:.1e} m: smallest rate {gx:.3g} /s, loss after 2.5 s {1 - math.exp(-gx*tau):.3f}')
    out['bmv_beyond_edge'] = ext
    out['itemD_repro'] = dict(noise_times_lambda=float(B1[i42]), ratio_minus_1=float(rep1), loss_min=float(loss[k]), loss_diff=float(rep2), map_max_diff=dmax,
                              reproduced=bool(okR), table=tabB, rate_at_52um=g52, loss_at_52um=1 - math.exp(-g52*tau))

    np.savez(os.path.join(HERE, 'results', 'audit_map.npz'), lR=lR, lL=lL, left=left, left_new=left_new, G_lo=z['G_lo'], G_hi=z['G_hi'],
             **{f'lmin_{k}': np.array(r['lmin_line']) for k, r in exps.items()}, **{f'lmax_{k}': np.array(r['lmax_line']) for k, r in exps.items()})
    out['runtime_s'] = time.time() - T0
    say(f"\nruntime {out['runtime_s']:.0f} s")
    json.dump(out, open(os.path.join(HERE, 'results', 'audit.json'), 'w'), indent=1)
    open(os.path.join(HERE, 'results', 'audit.txt'), 'w').write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
