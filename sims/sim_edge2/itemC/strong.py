"""Item C: one clock-rate curve against three strong-field numbers.  Not a fit.  G = c = M = 1.

Model metric (ticks ~ f, hops ~ f^2):  ds^2 = -F dt^2 + (dr^2 + r^2 dOmega^2)/F,  F = f^2 = exp(2u), u = -1/r + c3/r^3.
So g_tt g_rr = -1 in these coordinates whatever f is; Schwarzschild in the same coordinates has
g_tt g_rr = -(1 - 1/(4 r^2))^2, and g_rr = 1 + 2U + 2U^2 here against 1 + 2U + (3/2)U^2 in general relativity.

1. geodesic numbers: shadow (critical impact parameter), ring frequency 1/b_c, eikonal damping (Lyapunov rate of the
   light ring), innermost-stable-orbit frequency; ratios to Schwarzschild; zero parameters at c3 = 0.
2. l = 2 quasinormal modes by time evolution in the tortoise coordinate (dr* = dr / (hop speed)) and a matrix-pencil
   fit.  Checked first on Schwarzschild (axial gravitational and scalar potentials).  The model's own wave operator is
   taken in two forms, because the rules so far do not single one out:
     A  wave operator of the metric above:            d2 psi/dt2 = F^2 lap psi        V = F^2 (l(l+1)/r^2 - u'^2 - u'')
     B  first-order transport with hop rate F:        d2 psi/dt2 = F div(F grad psi)  V = F^2 (l(l+1)/r^2 + 2u'/r)
   Both are scalar-type operators (each tally component moved like a scalar); the model has no derived analogue of
   the Regge-Wheeler potential, and no rotating solution.
3. the interval of c3 each data set allows.
Run: python3 strong.py -> results/itemC.json, .txt, itemC_curves.npz
"""
import json, math, os, sys, time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, ROOT)
import thresholds as TH

T0 = time.time(); LINES = []


def say(s=''):
    LINES.append(s); print(s, flush=True)


# ------------------------------------------------------------------------------------------ 1. geodesics
def geodesic(c3):
    """(shadow b_c, ring frequency, Lyapunov damping, ISCO frequency) for the model metric"""
    u = lambda r: -1/r + c3/r**3
    up = lambda r: 1/r**2 - 3*c3/r**4
    upp = lambda r: -2/r**3 + 12*c3/r**5
    F = lambda r: np.exp(2*u(r))
    # light ring: d/dr (r / F) = 0  <=>  1 - 2 r u' = 0
    rlo = max(3*math.sqrt(c3), 0.3) if c3 > 0 else 0.3            # outer root; for c3 > 0 the function has its minimum at 3 sqrt(c3)
    rc = brentq(lambda r: 1 - 2*r*up(r), rlo, 6.0)
    bc = rc/F(rc)
    # Lyapunov rate: gamma^2 = -(1/2) (dr/dr*)^2 ... for metric -F dt^2 + dr^2/F + R^2 dOmega^2 with R^2 = r^2/F:
    #   null radial equation (dr/dt)^2 = F^2 (1 - b^2 F^2 / r^2) =: W(r);  gamma = sqrt(W''(rc)/2)
    W = lambda r: F(r)**2*(1 - bc*bc*F(r)**2/r**2)
    h = 1e-4
    gam = math.sqrt(max((W(rc + h) - 2*W(rc) + W(rc - h))/h**2/2, 0.0))
    # circular timelike orbits: Omega^2 = F' / (R^2)',  L^2 = R^4 Omega^2 / (F - R^2 Omega^2);  ISCO = minimum of L^2
    Fp = lambda r: 2*up(r)*F(r)
    R2 = lambda r: r*r/F(r); R2p = lambda r: (2*r - r*r*2*up(r))/F(r)
    Om2 = lambda r: Fp(r)/R2p(r)
    L2 = lambda r: R2(r)**2*Om2(r)/(F(r) - R2(r)*Om2(r))
    ri = minimize_scalar(L2, bounds=(rc*1.3, 20), method='bounded', options=dict(xatol=1e-12)).x
    return np.array([bc, 1/bc, gam, math.sqrt(Om2(ri))]), rc, ri


GR = np.array([3*math.sqrt(3), 1/(3*math.sqrt(3)), 1/(3*math.sqrt(3)), 6**-1.5])


# ------------------------------------------------------------------------------------------ 2. quasinormal modes
def evolve(speed, V, x_ref_r, L=330.0, delta=0.05, tmax=260.0, x0=10.0, width=3.0, xobs=20.0):
    """evolve psi_tt = psi_xx - V psi on the diamond grid (step delta); x = tortoise coordinate with dr/dx = speed(r),
    r(x = 0) = x_ref_r.  Returns (t, psi at xobs)."""
    n = int(round(L/delta))
    xe = 2*delta*np.arange(-n//2, n//2 + 1); xo = xe[:-1] + delta
    grid = np.sort(np.concatenate([xe, xo]))
    neg = grid[grid <= 0][::-1]; pos = grid[grid >= 0]
    f = lambda x, r: speed(r)
    rp = solve_ivp(f, [0, pos[-1]], [x_ref_r], t_eval=pos, rtol=1e-11, atol=1e-13, method='DOP853').y[0]
    rn = solve_ivp(f, [0, neg[-1]], [x_ref_r], t_eval=neg, rtol=1e-11, atol=1e-13, method='DOP853').y[0]
    rgrid = np.concatenate([rn[::-1][:-1], rp])
    Vg = V(rgrid)
    Ve = np.interp(xe, grid, Vg); Vo = np.interp(xo, grid, Vg)
    ce = 1 - delta*delta*Ve/2; co = 1 - delta*delta*Vo/2
    even = np.exp(-(xe - x0)**2/(2*width**2)); odd = 0.5*co*(even[:-1] + even[1:])
    iobs = int(np.argmin(np.abs(xe - xobs)))
    ts, ys = [0.0], [even[iobs]]
    nsteps = int(tmax/(2*delta))
    for k in range(nsteps):
        new_e = even.copy(); new_e[1:-1] = ce[1:-1]*(odd[:-1] + odd[1:]) - even[1:-1]; new_e[0] = new_e[-1] = 0
        even = new_e
        odd = co*(even[:-1] + even[1:]) - odd
        ts.append(2*delta*(k + 1)); ys.append(even[iobs])
    return np.array(ts), np.array(ys), (grid, rgrid, Vg)


def pencil(t, y, t1, t2, order=6, stride=5):
    sel = (t >= t1) & (t <= t2); yy = y[sel][::stride]; dt = (t[1] - t[0])*stride
    N = len(yy); Lp = N//2
    Y = np.array([yy[i:i + Lp + 1] for i in range(N - Lp)])
    U, S, Vh = np.linalg.svd(Y, full_matrices=False)
    Vm = Vh[:order].conj().T
    z = np.linalg.eigvals(np.linalg.pinv(Vm[:-1]) @ Vm[1:])
    w = 1j*np.log(z)/dt
    w = w[(w.real > 0.05) & (w.imag < 0)]
    return w[np.argmax(w.imag)] if len(w) else complex('nan')          # least-damped oscillating pole


def qnm(speed, V, r0, windows=((45, 125), (50, 135), (55, 145), (40, 115))):
    t, y, prof = evolve(speed, V, r0)
    ws = np.array([pencil(t, y, a, b) for a, b in windows])
    return ws.mean(), float(np.abs(ws - ws.mean()).max()), (t, y), prof


def main():
    out = {}
    # ---------------- 1
    say("== C1. zero-parameter numbers (c3 = 0) against the pre-registered values ==")
    g0, rc, ri = geodesic(0.0); rel = g0/GR - 1
    names = ('shadow', 'ring_freq', 'damping', 'isco')
    okz = True
    for nm, v in zip(names, rel):
        ok = abs(v - TH.C_ZERO[nm]) <= TH.C_ZERO_TOL; okz &= ok
        say(f"   {nm:10s}: {v*100:+.2f}%  (pre-registered {TH.C_ZERO[nm]*100:+.1f}%): {'as registered' if ok else 'NOT as registered'}")
    say(f"   light ring at r = {rc:.4f}, innermost stable orbit at r = {ri:.4f} (isotropic-type radius, units of GM/c^2)")
    out['zero'] = dict(rel=dict(zip(names, rel.tolist())), as_registered=bool(okz), light_ring_r=rc, isco_r=ri)
    eht = TH.C_EHT['VLTI']; nsig = (rel[0] - eht[0])/eht[2]
    ehk = TH.C_EHT['Keck']; nsk = (rel[0] - ehk[0])/ehk[2]
    say(f"   shadow against EHT Sgr A*: {nsig:+.1f} sigma (VLTI prior, {eht[0]:+.2f} +{eht[2]:.2f} -{eht[1]:.2f}), {nsk:+.1f} sigma (Keck prior, {ehk[0]:+.2f} +{ehk[2]:.2f} -{ehk[1]:.2f})")
    out['eht_sigma'] = dict(VLTI=float(nsig), Keck=float(nsk))

    # ---------------- 2
    say("\n== C2. l = 2 quasinormal modes (time evolution + matrix-pencil fit; spread over four fit windows in brackets) ==")
    l = 2; ll = l*(l + 1)
    As = lambda r: 1 - 2/r
    res = {}
    for name, V, ref in (('Schwarzschild, axial gravitational', lambda r: As(r)*(ll/r**2 - 6/r**3), TH.C_SCHW_GRAV),
                         ('Schwarzschild, scalar', lambda r: As(r)*(ll/r**2 + 2/r**3), TH.C_SCHW_SCALAR)):
        w, sp, sig, prof = qnm(As, V, 3.0)
        err = abs(w - ref)/abs(ref); ok = err <= TH.C_QNM_TOL
        res[name] = dict(re=float(w.real), im=float(w.imag), spread=sp, ref_re=ref.real, ref_im=ref.imag, rel_err=float(err), ok=bool(ok))
        say(f"   {name:36s}: {w.real:.5f} {w.imag:+.5f}i  (+-{sp:.1e})   reference {ref.real:.5f} {ref.imag:+.5f}i   |difference|/|omega| = {err:.1e} (needed <= {TH.C_QNM_TOL}): {'PASS' if ok else 'FAIL'}")
        if 'grav' in name:
            sig_schw = sig
    u = lambda r: -1/r; up = lambda r: 1/r**2; upp = lambda r: -2/r**3
    Fm = lambda r: np.exp(2*u(r))
    VA = lambda r: Fm(r)**2*(ll/r**2 - up(r)**2 - upp(r))
    VB = lambda r: Fm(r)**2*(ll/r**2 + 2*up(r)/r)
    ws = res['Schwarzschild, scalar']; wsc = complex(ws['re'], ws['im'])
    sigs = {}
    for name, V in (('model, operator A (metric wave operator)', VA), ('model, operator B (transport form)', VB)):
        w, sp, sig, prof = qnm(Fm, V, 2.0)
        dre, dim = w.real/wsc.real - 1, w.imag/wsc.imag - 1
        dre_g, dim_g = w.real/TH.C_SCHW_GRAV.real - 1, w.imag/TH.C_SCHW_GRAV.imag - 1
        inband = abs(dre - TH.C_ZERO['ring_freq']) <= TH.C_QNM_EIKONAL_BAND and abs(dim - TH.C_ZERO['damping']) <= TH.C_QNM_EIKONAL_BAND
        res[name] = dict(re=float(w.real), im=float(w.imag), spread=sp, vs_schw_scalar=dict(freq=float(dre), damping=float(dim)),
                         vs_schw_grav=dict(freq=float(dre_g), damping=float(dim_g)), within_eikonal_band=bool(inband))
        sigs[name] = sig
        say(f"   {name:42s}: {w.real:.5f} {w.imag:+.5f}i  (+-{sp:.1e})   against the Schwarzschild scalar mode: frequency {dre*100:+.2f}%, damping {dim*100:+.2f}%"
            f"  (eikonal {TH.C_ZERO['ring_freq']*100:+.1f}%; within {TH.C_QNM_EIKONAL_BAND*100:.0f} points: {'yes' if inband else 'NO'})")
        say(f"   {'':42s}  against the gravitational mode 0.37367 - 0.08896i that a ringdown measures: frequency {dre_g*100:+.1f}%, damping {dim_g*100:+.1f}%")
    out['qnm'] = res
    np.savez(os.path.join(ROOT, 'results', 'itemC_curves.npz'), t=sig_schw[0], schw=sig_schw[1], **{('modelA' if 'A' in k.split(',')[1] else 'modelB'): v[1] for k, v in sigs.items()})

    # ---------------- 3
    say("\n== C3. what each data set allows for c3 (f = exp(-U + c3 U^3); beta stays 1) ==")
    c3s = np.linspace(-0.6, 0.6, 1201); tab = []
    for c in c3s:
        try:
            g, _, _ = geodesic(c); tab.append(g/GR - 1)
        except Exception:
            tab.append([np.nan]*4)
    tab = np.array(tab)
    dshadow, dfreq, ddamp, disco = tab.T; dtau = 1/(1 + ddamp) - 1

    def interval(vals, lo, hi):
        ok = (vals >= lo) & (vals <= hi) & np.isfinite(vals)
        if not ok.any():
            return None
        idx = np.nonzero(ok)[0]
        return [float(c3s[idx[0]]), float(c3s[idx[-1]])]
    iv = {}
    iv['EHT shadow, VLTI, 2 sigma'] = interval(dshadow, eht[0] - 2*eht[1], eht[0] + 2*eht[2])
    iv['EHT shadow, Keck, 2 sigma'] = interval(dshadow, ehk[0] - 2*ehk[1], ehk[0] + 2*ehk[2])
    for an, d in TH.C_GW.items():
        iv[f'GW250114 frequency, {an}, 90%'] = interval(dfreq, d['df'][0] - d['df'][1], d['df'][0] + d['df'][2])
        iv[f'GW250114 damping time, {an}, 90%'] = interval(dtau, d['dtau'][0] - d['dtau'][1], d['dtau'][0] + d['dtau'][2])
    c3_ring_end = float(c3s[np.isfinite(dshadow)].max())
    say(f"   scan: c3 from -0.6 to {c3_ring_end:.3f}; above that the light ring is gone (no shadow edge, no ringdown of this kind)")
    for k, v in iv.items():
        note = ' (lower end = scan edge)' if v and v[0] <= -0.599 else ''
        note += ' (upper end = light ring gone)' if v and v[1] >= c3_ring_end - 1e-9 else ''
        say(f"   {k:38s}: c3 in {('[%.3f, %.3f]' % tuple(v)) if v else 'no value in the scan'}{note}")
    lo = max(v[0] for k, v in iv.items() if v and ('VLTI' in k or 'pSEOBNR' in k)); hi = min(v[1] for k, v in iv.items() if v and ('VLTI' in k or 'pSEOBNR' in k))
    lo2 = max(v[0] for k, v in iv.items() if v and ('VLTI' in k or 'pyRing' in k)); hi2 = min(v[1] for k, v in iv.items() if v and ('VLTI' in k or 'pyRing' in k))
    say(f"   all three at once (EHT VLTI + pSEOBNR frequency + pSEOBNR damping time): {('c3 in [%.3f, %.3f]' % (lo, hi)) if lo <= hi else 'EMPTY'};"
        f"  with the looser pyRing intervals: {('c3 in [%.3f, %.3f]' % (lo2, hi2)) if lo2 <= hi2 else 'EMPTY'}")
    i0 = int(np.argmin(np.abs(c3s)))
    z = TH.C_GW['pSEOBNR']
    in_f = z['df'][0] - z['df'][1] <= dfreq[i0] <= z['df'][0] + z['df'][2]; in_t = z['dtau'][0] - z['dtau'][1] <= dtau[i0] <= z['dtau'][0] + z['dtau'][2]
    zr = TH.C_GW['pyRing']
    in_f2 = zr['df'][0] - zr['df'][1] <= dfreq[i0] <= zr['df'][0] + zr['df'][2]; in_t2 = zr['dtau'][0] - zr['dtau'][1] <= dtau[i0] <= zr['dtau'][0] + zr['dtau'][2]
    say(f"   c3 = 0: ring frequency {dfreq[i0]*100:+.1f}% -> {'inside' if in_f else 'OUTSIDE'} pSEOBNR [{(z['df'][0]-z['df'][1])*100:+.0f}%, {(z['df'][0]+z['df'][2])*100:+.0f}%], {'inside' if in_f2 else 'OUTSIDE'} pyRing;"
        f"  damping time {dtau[i0]*100:+.1f}% -> {'inside' if in_t else 'OUTSIDE'} pSEOBNR, {'inside' if in_t2 else 'OUTSIDE'} pyRing;  shadow within 2 sigma (VLTI): {'yes' if abs(nsig) <= 2 else 'NO'}")
    cmid = 0.5*(lo + hi) if lo <= hi else None
    if cmid is not None:
        k = int(np.argmin(np.abs(c3s - cmid)))
        say(f"   at c3 = {c3s[k]:+.3f}: shadow {dshadow[k]*100:+.1f}%, ring frequency {dfreq[k]*100:+.1f}%, damping time {dtau[k]*100:+.1f}%, ISCO frequency {disco[k]*100:+.1f}%; "
            f"clock rate has its minimum at r = {math.sqrt(3*c3s[k]) if c3s[k] > 0 else float('nan'):.2f} and rises again inside (no frozen core for c3 > 0)")
    out['c3'] = dict(light_ring_ends_at=c3_ring_end, intervals=iv, joint_pSEOBNR=[lo, hi] if lo <= hi else None, joint_pyRing=[lo2, hi2] if lo2 <= hi2 else None,
                     zero=dict(freq=float(dfreq[i0]), dtau=float(dtau[i0]), in_pSEOBNR_freq=bool(in_f), in_pSEOBNR_tau=bool(in_t), in_pyRing_freq=bool(in_f2), in_pyRing_tau=bool(in_t2)))
    np.savez(os.path.join(ROOT, 'results', 'itemC_c3.npz'), c3=c3s, shadow=dshadow, freq=dfreq, dtau=dtau, isco=disco)
    out['runtime_s'] = time.time() - T0
    say(f"\nruntime {out['runtime_s']:.0f} s")
    json.dump(out, open(os.path.join(ROOT, 'results', 'itemC.json'), 'w'), indent=1)
    open(os.path.join(ROOT, 'results', 'itemC.txt'), 'w').write('\n'.join(LINES) + '\n')
    open(os.path.join(ROOT, 'results', 'timing.txt'), 'a').write(f"itemC strong.py {out['runtime_s']:.0f} s\n")


if __name__ == '__main__':
    main()
