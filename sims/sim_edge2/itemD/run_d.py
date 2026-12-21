"""Item D: gravity-mediated entanglement.  Two superposed masses coupled only through burn records.

Part 1 (code check, exact): record-averaged state of the two masses from the engine (every record enumerated) and
        from an independent numpy reference; negativity must be 0.  Both "feels own record" options.
        Ablation: direct coupling reproduces the Bose et al. phases and a non-zero negativity.
Part 2 (headline): visibility of ONE mass of the proposal (1e-14 kg, 250 um, 2.5 s) over the surviving regime-G
        window (sim_edge/results/item1_map.npz), from burn back-action plus the gravity noise of the vacuum-floor
        record acting through the clock coupling.
Run: python3 run_d.py -> results/itemD.json, .txt, itemD_map.npz
"""
import json, math, os, sys, time, warnings
import numpy as np
from scipy.integrate import quad, IntegrationWarning
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, ROOT)
import thresholds as TH
sys.modules['edge2_thresholds'] = TH; del sys.modules['thresholds']       # sim_quantum has its own 'thresholds'
sys.path.insert(0, HERE)
from grav_engine import GravWorld, GravEngine  # noqa: E402
from engine import STAT, enumerate_runs  # noqa: E402

T0 = time.time(); LINES = []
# quad warns about round-off in the oscillatory k integrals at R0 <= 1e-6 m, where the rates are above 300 /s (loss = 1
# to 4 digits whatever the last digits of the integral are); the warning is silenced, not the numbers.
warnings.simplefilter('ignore', IntegrationWarning)
G, HBAR, M0 = 6.674e-11, 1.0546e-34, 1.6605e-27
AL, AR, BL, BR = (2, 1), (7, 1), (11, 1), (16, 1)                 # cells of 50 um: dx = 5, d = 9, closest 4, farthest 14
CELL = 50e-6


def say(s=''):
    LINES.append(s); print(s, flush=True)


def world(T, b, s, g=0.0, feel_own=True, direct=0.0):
    w = GravWorld(20, 3, T, b, s, g=g, feel_own=feel_own, direct=direct)
    w.massive('massA', 1.0); w.massive('massB', 1.0)
    terms = {((a[0], a[1], STAT, 0), (c[0], c[1], STAT, 0)): 0.5 for a in (AL, AR) for c in (BL, BR)}
    w.source(0, ['massA', 'massB'], terms)
    return w


def engine_rho(w):
    """record-averaged 4x4 state (basis LL, LR, RL, RR) by enumerating every record of the engine"""
    leaves = []

    def rec(eng):
        (q,) = eng.qs.values()
        amps, _ = eng._conditioned(q)
        v = np.array([amps.get(((a[0], a[1], STAT, 0), (c[0], c[1], STAT, 0)), 0) for a in (AL, AR) for c in (BL, BR)], complex)
        v /= np.linalg.norm(v)
        leaves.append(v)
        return len(leaves) - 1
    dist, n = enumerate_runs(lambda ch: GravEngine(w, ch), rec)
    rho = np.zeros((4, 4), complex)
    for k, p in dist.items():
        rho += p*np.outer(leaves[k], leaves[k].conj())
    return rho, n


def reference_rho(T, b, s, g, feel_own, soft=1.0):
    """independent reference: all records as arrays; Kraus factors and record-fed phases applied branch by branch"""
    sites = [AL, AR, BL, BR]
    occ = np.array([[1.0 if (sites[c] == (AL, AR)[a]) or (sites[c] == (BL, BR)[bb]) else 0.0 for c in range(4)] for a in range(2) for bb in range(2)])   # branch, site
    w = np.array([[1.0/max(abs(sites[c][0] - sites[c2][0]), soft) for c2 in range(4)] for c in range(4)])
    owner = [0, 0, 1, 1]                                          # which mass a site belongs to
    psi = np.full((1, 4), 0.5, complex)                           # un-normalised: |psi|^2 summed = record probability
    for _ in range(T):
        new = []
        for pat in range(16):
            hit = np.array([(pat >> c) & 1 for c in range(4)], float)
            p = b + s*occ                                         # branch, site
            fac = np.prod(np.where(hit[None, :] > 0, np.sqrt(p), np.sqrt(1 - p)), axis=1)
            mhat = (hit - b)/s
            ph = np.zeros(4)
            for br in range(4):
                a, bb = br >> 1, br & 1
                for mass, cell in ((0, a), (1, 2 + bb)):
                    for c2 in range(4):
                        if not feel_own and owner[c2] == mass:
                            continue
                        ph[br] += g*mhat[c2]*w[cell, c2]
            new.append(psi*(fac*np.exp(1j*ph))[None, :])
        psi = np.concatenate(new)
    return psi.T @ psi.conj(), len(psi)


def negativity(rho):
    pt = rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    ev = np.linalg.eigvalsh((pt + pt.conj().T)/2)
    return float(abs(ev[ev < 0].sum())), float(ev.min())


def vis_B(rho):
    rb = rho.reshape(2, 2, 2, 2).trace(axis1=0, axis2=2)
    return float(2*abs(rb[0, 1]))


# ------------------------------------------------------------------------------------------ headline formulas
def rates(R0, lam, m, dx, R, own=True):
    """(back-action rate, gravity-noise dephasing rate) of one superposed sphere, regime G (CSL(lambda, R0) burns,
    gravity sourced by the record).  Derivation in the report; S_rho = m0^2 / (4 (4 pi)^1.5 R0^3 lambda)."""
    fs = lambda x: np.where(x < 1e-3, 1 - x*x/10, 3*(np.sin(x) - x*np.cos(x))/np.maximum(x, 1e-3)**3)
    sinc = lambda x: np.sinc(x/np.pi)
    kb = lambda k: k*k*fs(k*R)**2*np.exp(-(k*R0)**2)*(1 - sinc(k*dx))
    kmax = 8/R0
    pts = sorted(set([p for p in (1/dx, 1/R, 1/R0) if p < kmax]))
    Fb = 4*R0**3/math.sqrt(math.pi)*quad(kb, 0, kmax, points=pts, limit=400)[0]
    g_ba = lam*(m/M0)**2*Fb
    ki = lambda k: (2 - 2*sinc(k*dx))*np.exp(-(k*R0)**2)*fs(k*R)**2/(k*k)
    I = 8*G*G*m*m*(quad(ki, 0, 1/dx, limit=200)[0] + quad(ki, 1/dx, kmax, points=[p for p in pts if p > 1/dx], limit=400)[0])
    if not own:
        # leave out the record inside the mass's own blur volume in each branch: weight (1 - chi), chi = exp(-r^2/4R0^2)
        pb = lambda r: erf(r/(math.sqrt(2)*R0))/r
        chi = lambda r: np.exp(-r*r/(4*R0*R0))
        c1 = quad(lambda r: pb(r)**2*(2*chi(r) - chi(r)**2)*4*math.pi*r*r, 0, 12*R0)[0]
        c2 = quad(lambda r: pb(r)*chi(r)*4*math.pi*r*r, 0, 12*R0)[0]
        I = max(I - 2*G*G*m*m*(c1 - 2*c2/dx), 0.0)
    S_rho = M0**2/(4*(4*math.pi)**1.5*R0**3*lam)
    return g_ba, S_rho*I/(2*HBAR**2)


def main():
    out = {}
    # ---------------------------------------------------------------- part 1: exact code check
    say("== D1. two superposed masses, exact record-averaged state (engine: every record enumerated) ==")
    Tt = 3; b, s = 0.30, 0.05                                     # floor-dominated burns (regime G): b >> s m
    g = 0.02
    say(f"   lattice: A at x = 2 / 7, B at x = 11 / 16 (cells of 50 um); {Tt} ticks; burn floor b = {b}, signal s = {s}; clock coupling g = {g}")
    say("   variant                                   | records | negativity   min eigenvalue of partial transpose | engine vs reference max|d rho| | visibility of B (burns only -> with clock coupling)")
    rows = {}
    rho0, _ = engine_rho(world(Tt, b, s, 0.0))
    for name, own in (('record-coupled, mass feels its own record', True), ('record-coupled, own record left out', False)):
        rho, n = engine_rho(world(Tt, b, s, g, own)); ref, nr = reference_rho(Tt, b, s, g, own)
        neg, mn = negativity(rho); dmax = float(np.abs(rho - ref).max())
        ok = neg <= TH.D_NEG_MAX and dmax <= TH.D_REF_TOL
        rows[name] = dict(records=n, negativity=neg, min_pt_eig=mn, max_drho=dmax, vis_B_burns_only=vis_B(rho0), vis_B=vis_B(rho), vis_B_ref=vis_B(ref),
                          trace=float(rho.trace().real), ok=bool(ok))
        say(f"   {name:41s} | {n:7d} | {neg:.2e}     {mn:+.3e}                         | {dmax:.2e}                      | {vis_B(rho0):.6f} -> {vis_B(rho):.6f}   {'PASS' if ok else 'FAIL'}")
    # stronger coupling, to show the phase noise at work
    for gg in (0.1,):
        rho, n = engine_rho(world(Tt, b, s, gg, True)); ref, _ = reference_rho(Tt, b, s, gg, True); neg, mn = negativity(rho)
        rows[f'record-coupled, g = {gg}'] = dict(negativity=neg, min_pt_eig=mn, max_drho=float(np.abs(rho - ref).max()), vis_B=vis_B(rho))
        say(f"   {'record-coupled, own record, g = %.1f' % gg:41s} | {n:7d} | {neg:.2e}     {mn:+.3e}                         | {np.abs(rho - ref).max():.2e}                      | {vis_B(rho0):.6f} -> {vis_B(rho):.6f}")
    # direct-coupling ablation with the proposal's numbers
    P = TH.D_BOSE
    gtot = G*P['m']**2*P['tau']/(HBAR*CELL)                      # phase for one cell of separation
    Td = 5
    wd = world(Td, 0.0, 0.0, direct=gtot/Td)
    rho, n = engine_rho(wd)
    psi = np.linalg.eigh(rho)[1][:, -1]; psi = psi/psi[0]*abs(psi[0])
    common = np.angle(psi[0])
    dLR, dRL = float(np.angle(psi[1]) - common), float(np.angle(psi[2]) - common)
    neg, mn = negativity(rho)
    okp = abs(dRL - TH.D_PHASES[0]) <= TH.D_PHASE_TOL and abs(dLR - TH.D_PHASES[1]) <= TH.D_PHASE_TOL
    okn = abs(neg - TH.D_NEG_DIRECT) <= TH.D_NEG_DIRECT_TOL
    rows['direct coupling (ablation)'] = dict(dphi_RL=dRL, dphi_LR=dLR, negativity=neg, phases_ok=bool(okp), negativity_ok=bool(okn), purity=float((rho @ rho).trace().real))
    say(f"   direct coupling (ablation, no burns)       | {n:7d} | {neg:.4f} (pre-registered {TH.D_NEG_DIRECT:.4f})  phases RL {dRL:+.3f}, LR {dLR:+.3f} rad (pre-registered +0.44, -0.13): "
        f"{'as predicted: entangles' if (okp and okn) else 'NOT as predicted'}")
    out['exact'] = rows

    # ---------------------------------------------------------------- part 2: headline
    say("\n== D2. one mass of the proposal: visibility after 2.5 s over the surviving regime-G window ==")
    m, dx, tau = P['m'], P['dx'], P['tau']; R = (3*m/(4*math.pi*P['density']))**(1/3.0)
    say(f"   m = {m:g} kg (radius {R*1e6:.2f} um at {P['density']:g} kg/m^3), superposition {dx*1e6:g} um, {tau} s; entangling phase rate of the proposal: {TH.D_PHASES[0]/tau:.2f} rad/s")
    z = np.load(os.path.join(ROOT, '..', 'sim_edge', 'results', 'item1_map.npz'))
    lR, lL, left = z['lR'], z['G_lr'], z['G_left'] > 0
    loss = {True: np.full(left.shape, np.nan), False: np.full(left.shape, np.nan)}
    gam = {}
    for i, r0 in enumerate(10.0**lR):
        if not left[i].any():
            continue
        for own in (True, False):
            gb1, gn1 = rates(r0, 1.0, m, dx, R, own)              # back-action ~ lambda, noise ~ 1/lambda
            lam = 10.0**lL
            tot = gb1*lam + gn1/lam
            loss[own][i] = np.where(left[i], 1 - np.exp(-tot*tau), np.nan)
            gam[(i, own)] = (gb1, gn1)
    say("   blur length R0 [m] | surviving lambda [1/s]   | loss at lower edge, upper edge | smallest loss inside (at lambda)       | best possible at any lambda: rate [1/s], loss | own record left out: smallest loss inside")
    tab = []
    for r0t in (1e-8, 1e-7, 1e-6, 1e-5, 4e-5):
        i = int(np.argmin(np.abs(lR - math.log10(r0t))))
        if not left[i].any():
            continue
        idx = np.nonzero(left[i])[0]; lo, hi = idx[0], idx[-1]
        k = int(np.nanargmin(loss[True][i])); k2 = int(np.nanargmin(loss[False][i]))
        gb1, gn1 = gam[(i, True)]; gmin = 2*math.sqrt(gb1*gn1)
        row = dict(R0=float(10**lR[i]), lam_lo=float(10**lL[lo]), lam_hi=float(10**lL[hi]), loss_lo=float(loss[True][i][lo]), loss_hi=float(loss[True][i][hi]),
                   loss_min=float(loss[True][i][k]), lam_at_min=float(10**lL[k]), rate_min_any_lambda=gmin, loss_min_any_lambda=1 - math.exp(-gmin*tau),
                   loss_min_noown=float(loss[False][i][k2]), backaction_per_lambda=gb1, noise_times_lambda=gn1)
        tab.append(row)
        say(f"   {row['R0']:8.1e}           | {row['lam_lo']:.1e} .. {row['lam_hi']:.1e}   | {row['loss_lo']:.4f}, {row['loss_hi']:.4f}                 | {row['loss_min']:.4f} ({row['lam_at_min']:.1e})"
            f"                   | {gmin:9.3g}, {row['loss_min_any_lambda']:.4f}                         | {row['loss_min_noown']:.4f}")
    out['table'] = tab
    best = {}
    for own in (True, False):
        k = np.unravel_index(np.nanargmin(loss[own]), loss[own].shape)
        best[own] = dict(loss=float(loss[own][k]), visibility=float(1 - loss[own][k]), R0=float(10**lR[k[0]]), lam=float(10**lL[k[1]]),
                         share_of_window_below_critic=float(np.nanmean(loss[own][left] < TH.D_CRITIC_ESTIMATE)),
                         share_of_window_above_0p9=float(np.nanmean(loss[own][left] > 0.9)), largest_loss=float(np.nanmax(loss[own])))
    b1, b2 = best[True], best[False]
    say(f"   HEADLINE: smallest visibility loss anywhere in the surviving window: {b1['loss']:.3f} (visibility {b1['visibility']:.3f}) at R0 = {b1['R0']:.1e} m, lambda = {b1['lam']:.1e} /s;"
        f" with the own record left out: {b2['loss']:.3f} (visibility {b2['visibility']:.3f}) at R0 = {b2['R0']:.1e} m, lambda = {b2['lam']:.1e} /s")
    say(f"   share of the window with loss below the critic's 0.03: {b1['share_of_window_below_critic']:.3f}; with loss above 0.9: {b1['share_of_window_above_0p9']:.3f}; largest loss {b1['largest_loss']:.4f}")
    exp_ok = b1['loss'] >= TH.D_LOSS_MIN_EXPECTED
    say(f"   pre-registered expectation (smallest loss >= {TH.D_LOSS_MIN_EXPECTED}): {'holds' if exp_ok else 'does NOT hold'} with the own record; "
        f"{'holds' if b2['loss'] >= TH.D_LOSS_MIN_EXPECTED else 'does NOT hold'} without.  Critic's 'below {TH.D_CRITIC_ESTIMATE} everywhere': {'holds' if b1['largest_loss'] < TH.D_CRITIC_ESTIMATE else 'does NOT hold'}")
    # what a mass would have to be for the superposition to survive: scale m at fixed dx, tau (rate ~ m^2 for R << R0)
    i = int(np.argmin(np.abs(lR - math.log10(b1['R0']))))
    gb1, gn1 = gam[(i, True)]; gmin = 2*math.sqrt(gb1*gn1)
    m_half = m*math.sqrt(math.log(2)/(gmin*tau))
    say(f"   at that R0 the rate is at least {gmin:.2f} /s whatever lambda is; it scales as m^2, so half visibility after {tau} s needs m <= {m_half:.1e} kg "
        f"(entangling phase then {TH.D_PHASES[0]*(m_half/m)**2:.3f} rad)")
    out['headline'] = dict(own_record=b1, own_record_left_out=b2, expectation_holds=bool(exp_ok), critic_holds=bool(b1['largest_loss'] < TH.D_CRITIC_ESTIMATE),
                           mass_for_half_visibility=m_half, sphere_radius=R)
    np.savez(os.path.join(ROOT, 'results', 'itemD_map.npz'), lR=lR, lL=lL, loss_own=loss[True], loss_noown=loss[False], left=left)
    out['runtime_s'] = time.time() - T0
    say(f"\nruntime {out['runtime_s']:.0f} s")
    json.dump(out, open(os.path.join(ROOT, 'results', 'itemD.json'), 'w'), indent=1)
    open(os.path.join(ROOT, 'results', 'itemD.txt'), 'w').write('\n'.join(LINES) + '\n')
    open(os.path.join(ROOT, 'results', 'timing.txt'), 'a').write(f"itemD run_d.py {out['runtime_s']:.0f} s\n")


if __name__ == '__main__':
    main()
