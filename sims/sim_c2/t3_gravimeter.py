"""T3: Kasevich-Chu gravimeter on the 1D walk with rule A (staggered coin, cos chi = t0 f^2) and control B (theta = m f).
Phase against the rule's own lattice eikonal, visibility with the clock gradient on / off, norm."""
import ctypes
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

import c2lib as L
import eik
import thresholds as TH

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
LIB = ctypes.CDLL(os.path.join(HERE, 'libcwalk.so'))
DP = ctypes.POINTER(ctypes.c_double)
LIB.evolve.restype = None
LIB.evolve.argtypes = [DP, ctypes.c_long, ctypes.c_long, DP, DP]
OUT, DATA = [], {}


def say(s=''):
    print(s, flush=True)
    OUT.append(s)


def ptr(a):
    return a.ctypes.data_as(DP)


def evolve(psi, nsteps, th):
    c, s = np.ascontiguousarray(np.cos(th)), np.ascontiguousarray(np.sin(th))
    LIB.evolve(ptr(psi), psi.shape[1], nsteps, ptr(c), ptr(s))


def pulse(psi, omega, kappa):
    x = np.arange(psi.shape[1])
    c, s, ph = math.cos(omega/2), math.sin(omega/2), np.exp(1j*kappa*x)
    out = np.empty_like(psi)
    for comp in (0, 1):
        p1, p2 = psi[comp], psi[2 + comp]
        out[comp] = c*p1 - 1j*s*np.conj(ph)*p2
        out[2 + comp] = -1j*s*ph*p1 + c*p2
    return out


def coherence(psi, kappa, dk=0.0):
    x = np.arange(psi.shape[1])
    ph = np.exp(1j*(kappa + dk)*x)
    return complex((np.conj(psi[2])*ph*psi[0]).sum() + (np.conj(psi[3])*ph*psi[1]).sum())


def matched(psi, kappa):
    """largest |sum_x conj(psi2(x + d)) exp(i (kappa + dk) x) psi1(x)| over one displacement (d, dk); d by parabola."""
    N = psi.shape[1]
    x = np.arange(N)
    F2 = [np.conj(np.fft.fft(psi[2])), np.conj(np.fft.fft(psi[3]))]

    def best(dk, full=False):
        ph = np.exp(1j*(kappa + dk)*x)
        G = np.abs(np.fft.ifft(F2[0]*np.fft.fft(ph*psi[0]) + F2[1]*np.fft.fft(ph*psi[1])))
        j = int(np.argmax(G))
        y0, y1, y2 = G[(j - 2) % N], G[j], G[(j + 2) % N]          # the state lives on one parity class: lags are even
        den = y0 - 2*y1 + y2
        off = 0.0 if den == 0 else 0.5*(y0 - y2)/den
        pk = y1 - 0.25*(y0 - y2)*off
        d = (j + 2*off + N/2) % N - N/2
        return (pk, d) if full else -pk
    r = minimize_scalar(best, bounds=(-2e-3, 2e-3), method='bounded', options=dict(xatol=1e-10))
    pk, d = best(r.x, True)
    return pk, d, r.x


def gravimeter(N, T, m, kappa, g, sigma0, xc, t0, p, odd=False):
    x = np.arange(N)
    f = 1.0 + g*(x - xc - (1 if odd else 0))
    th = L.theta_field(x, f, m, t0, p)
    if odd:                                                    # same packet one cell over: it lives on the odd sites
        R, Lw = L.smooth_band_packet(N, float(xc), sigma0, 0.0, th[xc + 1], th[xc + 2], band=+1, trial=(1.0, -1.0))
        R, Lw = np.roll(R, 1), np.roll(Lw, 1)
    else:
        R, Lw = L.smooth_band_packet(N, float(xc), sigma0, 0.0, th[xc], th[xc + 1], band=+1, trial=(1.0, -1.0))
    psi = np.zeros((4, N), complex)
    psi[0], psi[1] = R, Lw
    psi = pulse(psi, math.pi/2, kappa)
    evolve(psi, T, th)
    psi = pulse(psi, math.pi, kappa)
    evolve(psi, T, th)
    n2 = float((np.abs(psi)**2).sum())
    return coherence(psi, kappa), n2, psi, float(np.max(t0*f**p)) if p else 0.0


def run(tag, m, kappa, t0, p, registered=True):
    G = TH.GRAV
    N, T, xc = G['N'], G['T'], G['x_c']
    g = G['phase_std']/(kappa*T*T)
    sig = math.sqrt(T/m)
    t1 = time.time()
    Cg, n2g, psig, tmax = gravimeter(N, T, m, kappa, g, sig, xc, t0, p)
    C0, n20, psi0, _ = gravimeter(N, T, m, kappa, 0.0, sig, xc, t0, p)
    dphi = float(np.angle(Cg*np.conj(C0)))
    ref, ray, ray0 = eik.gravity_phase(m, g, xc, t0, p, xc, kappa, T)
    rel = dphi/ref - 1
    Vg, V0 = 2*abs(Cg)/n2g, 2*abs(C0)/n20
    pg, dg, dkg = matched(psig, kappa)
    p0, d0, dk0 = matched(psi0, kappa)
    Vmg, Vm0 = 2*pg/n2g, 2*p0/n20
    x = np.arange(N)
    dens = (np.abs(psig)**2).sum(axis=0)
    fall = float((dens*x).sum()/dens.sum()) - xc
    edge = float(dens[:200].sum() + dens[-200:].sum())
    c2 = t0*t0 if p else 1.0
    std = kappa*g*T*T
    okp = abs(rel) <= TH.GRAV_PHASE_TOL
    okv = abs(1 - Vg/V0) <= TH.VIS_TOL
    okm = abs(1 - Vmg/Vm0) <= TH.VIS_TOL
    okn = max(abs(n2g - 1), abs(n20 - 1)) <= TH.NORM_TOL
    say(f"   {tag}: m = {m}, kappa = {kappa}, g = {g:.3e}, t0 = {t0}, largest hop amplitude on the ring {tmax:.4f}")
    say(f"      phase sim {dphi:+.6f} rad, eikonal {ref:+.6f}, sim/eikonal - 1 = {rel:+.2e} (needed <= {TH.GRAV_PHASE_TOL:.0e}): {'PASS' if okp else 'FAIL'}")
    say(f"      |phase| / (kappa g T^2) = {abs(dphi)/std:.5f};  / (kappa g c^2 T^2) with c = vacuum hop speed {math.sqrt(c2):.2f}: {abs(dphi)/(std*c2):.5f}")
    say(f"      raw visibility: gradient on {Vg:.8f}, off {V0:.8f}, |1 - on/off| = {abs(1 - Vg/V0):.2e} (needed <= {TH.VIS_TOL:.0e}): {'PASS' if okv else 'FAIL'}")
    say(f"      mode-matched visibility: on {Vmg:.8f} (dx = {dg:+.3f} cells, dk = {dkg:+.2e}), off {Vm0:.8f} (dx = {d0:+.3f}, dk = {dk0:+.2e}), |1 - on/off| = {abs(1 - Vmg/Vm0):.2e}: {'PASS' if okm else 'FAIL'}")
    say(f"      eikonal end mismatch of the two arms, gradient on: dx = {ray['dx']:+.3f} cells, dk = {ray['dk']:+.2e}; off: dx = {ray0['dx']:+.3f}, dk = {ray0['dk']:+.2e}; arm separation at T {ray['sep']:.0f} cells")
    say(f"      |norm^2 - 1| = {abs(n2g - 1):.1e} (on), {abs(n20 - 1):.1e} (off) (needed <= {TH.NORM_TOL:.0e}): {'PASS' if okn else 'FAIL'}; mean fall {fall:+.0f} cells (eikonal {ray['fall']:+.0f}); share within 200 cells of the seam {edge:.1e}  [{time.time() - t1:.0f} s]")
    sector = None
    if p:
        Co, n2o, _, _ = gravimeter(N, T, m, kappa, g, sig, xc, t0, p, odd=True)
        loss = 1 - abs(Cg + Co)/(abs(Cg) + abs(Co))
        sector = dict(C_even=[Cg.real, Cg.imag], C_odd=[Co.real, Co.imag], rel=abs(Co/Cg - 1), ens_loss=loss, norm_dev=abs(n2o - 1))
        say(f"      POST HOC sublattice test: C_even = {Cg.real:+.9f}{Cg.imag:+.9f}i, C_odd = {Co.real:+.9f}{Co.imag:+.9f}i, |C_odd/C_even - 1| = {abs(Co/Cg - 1):.2e}, "
            f"ensemble visibility loss {loss:.2e} (compare 1e-06): {'below' if abs(loss) <= TH.VIS_TOL and abs(Co/Cg - 1) <= 1e-3 else 'ABOVE'}")
    DATA[tag] = dict(sector=sector, m=m, kappa=kappa, g=g, t0=t0, p=p, registered=registered, phase=dphi, eikonal=ref, rel=rel, std_ratio=abs(dphi)/std, std_ratio_c2=abs(dphi)/(std*c2),
                     V_on=Vg, V_off=V0, V_dev=abs(1 - Vg/V0), Vmm_on=Vmg, Vmm_off=Vm0, Vmm_dev=abs(1 - Vmg/Vm0), mm=dict(dx_on=dg, dk_on=dkg, dx_off=d0, dk_off=dk0),
                     eik_dx=ray['dx'], eik_dk=ray['dk'], norm_dev=max(abs(n2g - 1), abs(n20 - 1)), fall=fall, eik_fall=ray['fall'], edge=edge,
                     ok_phase=bool(okp), ok_vis_raw=bool(okv), ok_vis_mm=bool(okm), ok_norm=bool(okn))


if __name__ == '__main__':
    t0_ = time.time()
    G = TH.GRAV
    say(f"== T3 gravimeter (pi/2, pi, pi/2 at 0, T, 2T), N = {G['N']}, T = {G['T']} steps, f = 1 + g (x - {G['x_c']}), kappa g T^2 = {G['phase_std']} ==")
    run('A (registered)', G['m'], G['kappa'], G['t0'], 2)
    run('B control (registered geometry)', G['m'], G['kappa'], 1.0, 0)
    if '--extra' in sys.argv:
        run('A, m = 0.1 (extra)', 0.1, 0.003, G['t0'], 2, registered=False)
        run('A, t0 = 0.98 (extra)', G['m'], G['kappa'], 0.98, 2, registered=False)
        run('C control (extra)', G['m'], G['kappa'], G['t0'], 1, registered=False)
    DATA['runtime_s'] = time.time() - t0_
    say(f"\n(runtime {DATA['runtime_s']:.0f} s)")
    json.dump(DATA, open(os.path.join(RES, 't3.json'), 'w'), indent=1)
    open(os.path.join(RES, 't3.txt'), 'w').write('\n'.join(OUT) + '\n')
