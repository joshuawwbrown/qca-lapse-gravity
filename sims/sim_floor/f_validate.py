"""Plan F validation (run before the registered scans; results/validate.txt):
 V0  the copied time-domain code reproduces a stored sim_splice core scan (same numbers as sim_splice/results/scan).
 V1  iterative solve = dense solve on small rings (both incidence types).
 V2  frequency-domain scattering = time-domain C stepper: a narrow-band packet (plane wave across the ring in row channel m_in, Gaussian
     along the columns) is stepped through one seam; the share of the packet that left row channel m_in and the share at |k_x| > pi/4
     are compared with the frequency-domain channel fluxes averaged over the packet's spectrum.  m_in = 0 and oblique incidence.
"""
import json
import math
import os
import sys
import time

import numpy as np

import f_lib as F
import f_tdlib as TD

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=''):
    print(s, flush=True)
    out.append(s)


def td_run(rule, N, m_in, q0y, sy):
    """time domain: ring of N columns, one start at row NY/2; packet centred NY/4 rows below it; returns (left channel m_in, at |k_x| > pi/4, norm error, spectrum)"""
    NY = 4*int(math.ceil(4*sy))
    mesh = TD.build(2.0/NY, 'wall', dict(NY=NY, NB=N, SEC=(0, N)))
    assert mesh['nd'] == 1
    ra = TD.rule_arrays(mesh, rule)
    Ns, off = mesh['N'], mesh['off']
    kx = 2*math.pi*m_in/N
    yr = np.arange(NY)
    env = np.exp(-((yr - NY/4)**2)/(4*sy*sy) + 1j*q0y*yr)
    qy = 2*np.pi*np.fft.fftfreq(NY)
    Gq = np.fft.fft(env)
    w = np.arccos(np.clip(math.cos(2*kx)*np.cos(2*qy), -1, 1))            # positive band, branch valid near the G valley
    keep = np.abs(qy - q0y) < 8.0/sy                                      # the packet's band (weights below e^-128 outside)
    rho = np.zeros(NY, complex)
    for i in np.nonzero(keep)[0]:
        z = np.exp(2j*qy[i])
        rho[i] = np.exp(1j*w[i])*z*math.sin(2*kx)/(1 - np.exp(1j*w[i])*z*math.cos(2*kx))
    a, b = np.fft.ifft(Gq*keep), np.fft.ifft(Gq*keep*rho)
    yy = np.repeat(np.arange(NY), Ns)
    jj = np.arange(mesh['tot']) - off[yy]
    ph = np.exp(1j*kx*jj)
    ph[yy >= NY//2] = 0.0                                                 # the packet starts below the seam (its tail above is < 1e-5)
    p1, p2 = (0.5*(a + b))[yy]*ph, (0.5j*(a - b))[yy]*ph
    nrm = math.sqrt((np.abs(p1)**2 + np.abs(p2)**2).sum())
    p1, p2 = np.ascontiguousarray(p1/nrm), np.ascontiguousarray(p2/nrm)
    wts = (np.abs(Gq)**2*(1 + np.abs(rho)**2))[keep]
    spec = (w[keep], wts/wts.sum())
    vy = 2*math.cos(2*kx)*math.sin(2*q0y)/math.sin(math.acos(math.cos(2*kx)*math.cos(2*q0y)))
    T = int(round((NY/2)/vy))
    TD.step(mesh, ra, p1, p2, 0.0, T)
    norm = float((np.abs(p1)**2 + np.abs(p2)**2).sum())
    left = inter = 0.0
    for lo, hi in ((0, NY//2), (NY//2, NY)):
        n = int(Ns[lo])
        for f in (p1, p2):
            blk = np.fft.fft(f[off[lo]:off[hi]].reshape(hi - lo, n), axis=1)/math.sqrt(n)
            P = (np.abs(blk)**2).sum(0)
            k = 2*np.pi*np.fft.fftfreq(n)
            left += P.sum() - P[m_in % n]
            inter += P[np.abs(k) > math.pi/4].sum()
    return left, inter, abs(norm - 1), spec, NY, T


def fd_avg(rule, N, m_in, spec, npts=61):
    """frequency domain, averaged over the packet's spectrum (weights binned on npts frequencies)"""
    w, wt = spec
    lo, hi = np.quantile(w, 0.0), w.max()
    cdf_order = np.argsort(w)
    w, wt = w[cdf_order], wt[cdf_order]
    c = np.cumsum(wt)
    wlo, whi = w[np.searchsorted(c, 1e-7)], w[min(len(w) - 1, np.searchsorted(c, 1 - 1e-7))]
    grid = np.linspace(wlo, whi, npts)
    dens = np.interp(grid, w, wt/np.gradient(w))                           # spectral density of the packet
    dens /= dens.sum()
    left = inter = 0.0
    for wi, di in zip(grid, dens):
        r = F.Seam(rule, N, float(wi)).solve(m_in=m_in)
        left += di*(1 - r['P_spec'])
        inter += di*r['P_inter']
    return left, inter


if __name__ == '__main__':
    t0 = time.time()
    say('== V0 copied time-domain code against a stored sim_splice core scan ==')
    r = TD.core_scan('S-cos-8', 0.1)
    stored = json.load(open(os.path.join(HERE, '..', 'sim_splice', 'results', 's1.json')))
    say(f"   core_scan S-cos-8 q 0.1: sigma_tot {r['sigma_tot']:.6e}, sigma_inter_x {r['sigma_inter_x']:.6e}, sigma_gamma {r['sigma_gamma']:.6e}"
        f"   (sim_splice s1.txt prints sigma_inter 4.04e-05, sigma_gamma 2.01e-02)")
    ok0 = abs(r['sigma_inter_x']/4.04e-05 - 1) < 0.005 and abs(r['sigma_gamma']/2.01e-02 - 1) < 0.005
    say(f"   same as stored to the printed digits: {ok0}")

    say('\n== V1 iterative against dense solve ==')
    worst = 0.0
    for rule, M, qt, m_in in (('S-cos-8', 4.125, 0.4, 0), ('S-cos-16', 4.125, 0.1, 0), ('reflect', 4.125, 0.1, 0), ('S-lin-8', 8.125, 0.1, 6), ('S-cos-16', 8.125, 0.05, 7)):
        N, q = F.ring(M, qt)
        s = F.Seam(rule, N, 2*q)
        rd, ri = s.solve(m_in=m_in, dense=True), s.solve(m_in=m_in)
        d = max(abs(ri[k] - rd[k])/max(abs(rd[k]), 1e-300) for k in ('sigma_G', 'sigma_G_tr', 'sigma_Y', 'sigma_H', 'sigma_X', 'T0'))
        worst = max(worst, d)
        say(f"   {rule:9s} N {N:5d} q {q:.4f} m_in {m_in}: iterations {ri['iters']}, residual {max(ri['resid']):.1e}, flux balance {ri['balance']:+.1e} (dense {rd['balance']:+.1e}), "
            f"largest relative difference of the readings {d:.1e}")
    say(f"   largest relative difference: {worst:.1e}")

    say('\n== V2 frequency domain against the time-domain stepper (narrow-band packet, sigma_q = q/48 along the columns) ==')
    say('   rule       N    m_in  q       NY     T   | left row channel m_in: time domain / frequency domain | at |k_x| > pi/4: time domain / frequency domain | norm error')
    worst2 = 0.0
    for rule, M, qt, m_in in (('S-cos-8', 4.125, 0.2, 0), ('reflect', 4.125, 0.2, 0), ('S-lin-8', 4.125, 0.2, 0), ('S-cos-8', 4.125, 0.1, 0),
                              ('S-cos-8', 8.125, 0.2, 5), ('S-lin-8', 8.125, 0.2, 7), ('S-cos-16', 8.125, 0.1, 6)):
        N, q = F.ring(M, qt)
        kx = 2*math.pi*m_in/N
        q0y = 0.5*math.acos(math.cos(2*q)/math.cos(2*kx))
        sy = 24.0/q0y
        left, inter, nerr, spec, NY, T = td_run(rule, N, m_in, q0y, sy)
        fl, fi = fd_avg(rule, N, m_in, spec)
        worst2 = max(worst2, abs(left/fl - 1), abs(inter/fi - 1))
        say(f"   {rule:9s} {N:4d}  {m_in:3d}  {q:.4f}  {NY:5d} {T:5d} | {left:.5e} / {fl:.5e}  ({left/fl - 1:+.2%})          | {inter:.5e} / {fi:.5e}  ({inter/fi - 1:+.2%})      | {nerr:.1e}")
    say(f"   largest relative difference: {worst2:.2%}")
    say(f"\nvalidation runtime {time.time() - t0:.0f} s")
    with open(os.path.join(HERE, 'results', 'validate.txt'), 'w') as f:
        f.write('\n'.join(out) + '\n')
    with open(os.path.join(HERE, 'results', 'validate.json'), 'w') as f:
        json.dump(dict(v0=bool(ok0), v1=float(worst), v2=float(worst2), runtime_s=time.time() - t0), f)
