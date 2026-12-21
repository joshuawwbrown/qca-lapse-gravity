"""Item 8 driver: Kasevich-Chu gravimeter on the two-amplitude walk.  (a) fractional gates, (b) whole ticks with merges,
(b2) whole ticks unitary, (c) random funding; then motion + gravity + burns as an exact density-matrix block."""
import ctypes
import importlib.util
import json
import math
import os
import time

import numpy as np

import eikonal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location('edge4_thresholds', os.path.join(ROOT, 'thresholds.py'))
TH = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TH)
RES = os.path.join(ROOT, 'results')
LIB = ctypes.CDLL(os.path.join(HERE, 'libwalk.so'))
DP = ctypes.POINTER(ctypes.c_double)
LIB.evolve.restype = ctypes.c_long
LIB.evolve.argtypes = [DP, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, DP, ctypes.c_uint64, DP, ctypes.c_long, ctypes.c_long]
LIB.dm_evolve.restype = None
LIB.dm_evolve.argtypes = [DP, ctypes.c_long, ctypes.c_long, ctypes.c_double, ctypes.c_double, ctypes.c_double, DP]
OUT, DATA = [], {}
MODES = {'a': 0, 'b': 1, 'b2': 2, 'c': 3}


def say(s=''):
    print(s, flush=True)
    OUT.append(s)


def ptr(a):
    return a.ctypes.data_as(DP)


def evolve(psi, nticks, mode, theta0, g, xc, acc=None, seed=0, log_every=0):
    N = psi.shape[1]
    nlog = nticks//log_every if log_every else 0
    log = np.zeros(max(nlog, 1))
    if acc is None:
        acc = np.zeros(N)
    LIB.evolve(ptr(psi), N, nticks, MODES[mode], theta0, g, xc, ptr(acc), seed, ptr(log), log_every, nlog)
    return log[:nlog]


def packet(N, x0, sigma, theta):
    """Gaussian at rest in the band with eigenphase exp(-i w), w > 0, internal state 1.  Rows: s1 R, s1 L, s2 R, s2 L."""
    x = np.arange(N)
    gs = np.exp(-((x - x0)/sigma)**2/4.0)
    R, L = np.fft.fft(gs/math.sqrt(2)), np.fft.fft(-gs/math.sqrt(2))
    k = 2*np.pi*np.fft.fftfreq(N)
    c, s = math.cos(theta), math.sin(theta)
    lam = np.exp(-1j*np.arccos(c*np.cos(k)))
    vR, vL = np.exp(-1j*k)*1j*s, lam - np.exp(-1j*k)*c
    nv = np.sqrt(np.abs(vR)**2 + np.abs(vL)**2)
    vR, vL = vR/nv, vL/nv
    amp = np.conj(vR)*R + np.conj(vL)*L
    psi = np.zeros((4, N), complex)
    psi[0], psi[1] = np.fft.ifft(amp*vR), np.fft.ifft(amp*vL)
    return psi/np.sqrt((np.abs(psi)**2).sum())


def pulse(psi, omega, kappa):
    x = np.arange(psi.shape[1])
    c, s, ph = math.cos(omega/2), math.sin(omega/2), np.exp(1j*kappa*x)
    out = np.empty_like(psi)
    for comp in (0, 1):
        p1, p2 = psi[comp], psi[2 + comp]
        out[comp] = c*p1 - 1j*s*np.conj(ph)*p2
        out[2 + comp] = -1j*s*ph*p1 + c*p2
    return out


def coherence(psi, kappa):
    x = np.arange(psi.shape[1])
    ph = np.exp(1j*kappa*x)
    return complex((np.conj(psi[2])*ph*psi[0]).sum() + (np.conj(psi[3])*ph*psi[1]).sum())


def gravimeter(N, T, theta0, kappa, g, sigma0, xc, mode='a', seed=0, log_every=0):
    psi = pulse(packet(N, xc, sigma0, theta0), math.pi/2, kappa)
    acc = np.random.default_rng(TH.SEED).random(N)             # per-cell clock phases
    l1 = evolve(psi, T, mode, theta0, g, xc, acc, seed, log_every)
    psi = pulse(psi, math.pi, kappa)
    l2 = evolve(psi, T, mode, theta0, g, xc, acc, seed + 1, log_every)
    n2 = float((np.abs(psi)**2).sum())
    return coherence(psi, kappa), n2, np.concatenate([l1, l2]), psi


def burn_factor(n, b, sm, R0):
    """F as a function of a real separation d (periodic ring of n cells)."""
    c = np.arange(n)

    def K(off):
        d = (c - off + n/2) % n - n/2
        if R0 <= 0:
            return (np.abs(d) < 0.5).astype(float)
        k = np.exp(-d**2/(2*R0**2))
        return k/np.exp(-((c + n/2) % n - n/2)**2/(2*R0**2)).sum()

    p0 = b + sm*K(0.0)

    def F(d):
        p1 = b + sm*K(d)
        return float(np.prod(np.sqrt(p0*p1) + np.sqrt((1 - p0)*(1 - p1))))
    return F


def main():
    t0 = time.time()
    ok_all = True
    G = TH.G8
    N, T, xc = G['N'], G['T'], G['x_c']
    # ---------------------------------------------------------------- (a) at three masses
    say('== 8.1 rule (a), fractional gates: gravity phase against the lattice eikonal ==')
    DATA['a'] = {}
    keep = {}
    for th in TH.G8_THETAS:
        kap = 0.03*th
        g = 2.88/(kap*T*T)
        sig = math.sqrt(T/th)                                  # least final width
        t1 = time.time()
        Cg, n2g, _, psig = gravimeter(N, T, th, kap, g, sig, xc)
        C0, n20, _, _ = gravimeter(N, T, th, kap, 0.0, sig, xc)
        dphi = float(np.angle(Cg*np.conj(C0)))
        ref, ray = eikonal.gravity_phase(th, g, xc, xc, kap, T)
        std = kap*g*T*T
        V = 2*abs(Cg)/n2g
        rel = dphi/ref - 1
        ok = abs(rel) <= TH.G8_PHASE_TOL and V >= TH.G8_VIS_MIN_A and abs(n2g - 1) <= TH.NORM_TOL
        ok_all &= ok
        x = np.arange(N)
        dens = (np.abs(psig)**2).sum(axis=0)
        edge = float(dens[:200].sum() + dens[-200:].sum())
        say(f"   theta0 = {th}: kappa = {kap:.4f}, g = {g:.3e}; phase sim {dphi:+.6f} rad, eikonal {ref:+.6f}, sim/eikonal - 1 = {rel:+.2e} (needed <= {TH.G8_PHASE_TOL:.0e}); "
            f"standard kappa g T^2 = {std:.4f}: |sim|/standard - 1 = {abs(dphi)/std - 1:+.2e} (paper -theta^2/3 = {-th*th/3:+.2e}); visibility {V:.5f} (>= {TH.G8_VIS_MIN_A}); "
            f"|norm^2 - 1| = {abs(n2g - 1):.1e}; mean fall {float((dens*x).sum()/dens.sum()) - xc:+.0f} cells (eikonal {ray['fall']:+.0f}); share within 200 cells of the seam {edge:.1e}: "
            f"{'PASS' if ok else 'FAIL'}  [{time.time() - t1:.0f} s]")
        DATA['a'][str(th)] = dict(kappa=kap, g=g, phase=dphi, eikonal=ref, rel=rel, standard=std, std_rel=abs(dphi)/std - 1, vis=V, norm_dev=abs(n2g - 1), ok=bool(ok))
        keep[th] = (C0, kap, g, sig)

    # ---------------------------------------------------------------- (b), (b2), (c) at theta0 = 0.05
    th = G['theta0']
    C0, kap, g, sig = keep[th]
    ref, _ = eikonal.gravity_phase(th, g, xc, xc, kap, T)
    say(f"\n== 8.2 other ways the tick rate can enter (theta0 = {th}, same geometry, eikonal phase {ref:+.4f}) ==")
    psi = pulse(packet(N, xc, sig, th), math.pi/2, kap)
    acc = np.random.default_rng(TH.SEED).random(N)
    log = evolve(psi, TH.G8_B_TICKS, 'b', th, g, xc, acc, 0, 50)
    worst = float(np.abs(log - 1).max())
    first = next((50*(i + 1) for i, v in enumerate(log) if abs(v - 1) > TH.G8_B_NORM_FAIL), None)
    okb = worst >= TH.G8_B_NORM_FAIL
    ok_all &= okb
    say(f"   (b) whole ticks, arrivals merged: norm^2 after {TH.G8_B_TICKS} ticks {log[-1]:.4g}; first outside [0.95, 1.05] at tick {first}; "
        f"{'fails as predicted' if okb else 'NOT as predicted'} (interferometer not run to the end: the norm is not conserved)")
    DATA['b'] = dict(norm_log=log.tolist(), first_fail_tick=first, as_predicted=bool(okb))
    fmax = 1.0 + g*((N - 1) - xc)
    for mode in ('b2', 'c'):
        t1 = time.time()
        Cg, n2, _, _ = gravimeter(N, T, th, kap, g, sig, xc, mode=mode, seed=TH.SEED)
        dphi = float(np.angle(Cg*np.conj(C0)))
        V = 2*abs(Cg)/n2
        row = dict(phase=dphi, rel=dphi/ref - 1, vis=V, norm_dev=abs(n2 - 1))
        txt = f"   ({mode}) phase {dphi:+.4f} rad (sim/eikonal - 1 = {dphi/ref - 1:+.2e}), visibility {V:.4f}, -ln V = {-math.log(V):.4f}, |norm^2 - 1| = {abs(n2 - 1):.1e}"
        if mode == 'c':
            fr = eikonal.fringe(th, g, xc, xc, kap, T, dense=True)
            tt = np.arange(1, 2*T + 1, 16.0)
            xa, xb = fr['pos'](tt)
            e = lambda x: (1 - (1 + g*(x - xc))/fmax)*((1 + g*(x - xc))/fmax)*(th*fmax)**2
            pred = float(0.5*(e(xa) + e(xb)).sum()*16)
            ratio = -math.log(V)/pred
            okc = abs(ratio - 1) <= TH.G8_C_EXP_TOL and abs(n2 - 1) <= 1e-9
            ok_all &= okc
            txt += f"; predicted -ln V = {pred:.4f}, ratio {ratio:.3f} (needed within {TH.G8_C_EXP_TOL}): {'PASS' if okc else 'FAIL'}"
            row.update(pred=pred, ratio=ratio, ok=bool(okc))
        say(txt + f"  [{time.time() - t1:.0f} s]")
        DATA[mode] = row
    say('   (c) extrapolated, eps = GM/Rc^2 = 6.96e-10 (Earth surface), Planck ticks [constants recalled]:')
    excl = True
    for atom, rate in TH.G8_C_RATE.items():
        ex = rate*TH.G8_C_HOLD_S
        excl &= (ex > TH.G8_C_EXCLUDE) if atom == 'Cs-133' else True
        say(f"       {atom}: decay rate {rate} /s -> exponent {ex:.0f} over the {TH.G8_C_HOLD_S:.0f} s caesium hold (Panda et al. 2024); excluded if > {TH.G8_C_EXCLUDE}")
    say(f"       verdict: (c) {'excluded' if excl else 'not excluded'} by the caesium hold; largest eps allowed at exponent 5: {6.96e-10*TH.G8_C_EXCLUDE/(TH.G8_C_RATE['Cs-133']*TH.G8_C_HOLD_S):.1e}")
    DATA['c']['excluded'] = bool(excl)
    ok_all &= excl

    # ---------------------------------------------------------------- burns: density matrix
    D = TH.G8_DM
    n, th, kap, Td, gd, sd = D['n'], D['theta0'], D['kappa'], D['T'], D['g'], D['sigma0']
    xcd = 560.0
    say(f"\n== 8.3 motion + gravity + burns: exact density-matrix block, {n} cells, theta0 = {th}, kappa = {kap}, T = {Td}, g = {gd} ==")
    Cg, n2, _, _ = gravimeter(n, Td, th, kap, gd, sd, xcd)
    C0, _, _, _ = gravimeter(n, Td, th, kap, 0.0, sd, xcd)
    refd, _ = eikonal.gravity_phase(th, gd, xcd, xcd, kap, Td)
    fr = eikonal.fringe(th, gd, xcd, xcd, kap, Td, dense=True)
    dphi = float(np.angle(Cg*np.conj(C0)))
    okp = abs(dphi/refd - 1) <= TH.G8_DM_PHASE_TOL
    ok_all &= okp
    tt = np.arange(1, 2*Td + 1, dtype=float)
    sep = np.abs(fr['sep'](tt))
    say(f"   pure state, no burns: gravity phase {dphi:+.5f} rad, eikonal {refd:+.5f}, sim/eikonal - 1 = {dphi/refd - 1:+.2e} (needed <= {TH.G8_DM_PHASE_TOL}): {'PASS' if okp else 'FAIL'}; "
        f"visibility {2*abs(Cg)/n2:.4f}; largest arm separation {sep.max():.1f} cells")
    DATA['dm'] = dict(phase=dphi, eikonal=refd, rel=dphi/refd - 1, vis_pure=2*abs(Cg)/n2, max_sep=float(sep.max()), ok_phase=bool(okp))

    def dm_run(Farr):
        psi = pulse(packet(n, xcd, sd, th), math.pi/2, kap)
        p1, p2 = psi[:2], psi[2:]
        rho = np.ascontiguousarray(np.einsum('ax,by->abxy', p1, np.conj(p2)))
        fp = ptr(Farr) if Farr is not None else None
        LIB.dm_evolve(ptr(rho), n, Td, th, gd, xcd, fp)
        x = np.arange(n)
        ph = np.exp(-1j*kap*x)
        rho = np.ascontiguousarray(np.conj(rho.transpose(1, 0, 3, 2))*ph[None, None, :, None]*ph[None, None, None, :])
        LIB.dm_evolve(ptr(rho), n, Td, th, gd, xcd, fp)
        return complex(sum((np.diagonal(rho[a, a])*np.exp(1j*kap*x)).sum() for a in (0, 1)))

    t1 = time.time()
    Cdm = dm_run(None)
    okv = abs(Cdm - Cg) <= 1e-10
    ok_all &= okv
    say(f"   density-matrix code with burns off vs the pure-state run: |difference of the fringe amplitude| = {abs(Cdm - Cg):.1e} (needed <= 1e-10): {'PASS' if okv else 'FAIL'}  [{time.time() - t1:.0f} s]")
    DATA['dm']['code_check'] = abs(Cdm - Cg)
    for nm, R0 in (('blurred kernel, R0 = 3 cells', D['R0']), ('point kernel (one cell)', 0.0)):
        F = burn_factor(n, D['b'], D['sm'], R0)
        Farr = np.array([F(float(d)) for d in range(n)])
        t1 = time.time()
        Cb = dm_run(Farr)
        pred = float(-sum(math.log(F(float(s))) for s in sep))
        meas = -math.log(abs(Cb)/abs(Cdm))
        shift = float(np.angle(Cb*np.conj(Cdm)))
        row = dict(pred=pred, meas=meas, ratio=meas/pred, phase_shift=shift, F_sat=Farr[n//2])
        if R0 > 0:
            ok = abs(meas/pred - 1) <= TH.G8_BURN_EXP_TOL and abs(shift) <= TH.G8_BURN_PHASE_TOL
            ok_all &= ok
            verdict = f"needed within {TH.G8_BURN_EXP_TOL} and |shift| <= {TH.G8_BURN_PHASE_TOL}: {'PASS' if ok else 'FAIL'}"
            row['ok'] = bool(ok)
        else:
            verdict = 'reported (no tolerance registered)'
        say(f"   {nm}: per-tick factor at full separation {Farr[n//2]:.6f}; -ln(V_burn/V_noburn) = {meas:.5f}, predicted from the eikonal separation {pred:.5f}, ratio {meas/pred:.4f}; "
            f"fringe phase moved by {shift:+.1e} rad; {verdict}  [{time.time() - t1:.0f} s]")
        DATA['dm'][nm] = row
    DATA['dm']['sep'] = sep[::4].tolist()
    DATA['pass'] = bool(ok_all)
    DATA['runtime_s'] = time.time() - t0
    say(f"\nITEM 8 overall: {'PASS' if ok_all else 'FAIL'}   (runtime {DATA['runtime_s']:.0f} s)")
    json.dump(DATA, open(os.path.join(RES, 'item8.json'), 'w'), indent=1)
    open(os.path.join(RES, 'item8.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
