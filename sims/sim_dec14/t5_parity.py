"""Test 5: the staggered-coin clock rule (rule A of sim_c2) on a lattice that has had cells inserted.  1D and 2D only.

Rule A gives light the speed f^2 by a coin angle +chi, -chi, +chi, ... (cos chi = f^2).  It needs a two-colouring of
the cells.  One inserted cell leaves two neighbours of equal sign: a parity slip.
(a) one slip in uniform f, 1D: share turned back against 1 - f^4.
(b) forty slips at random places.            (c) every cell doubled (+ + - -): exact Bloch speed.
(d) cells inserted in pairs.                 (e) 2D checkerboard, straight wall of slips, normal incidence.
Tetrahedral meshes: see the note printed at the end (not run).
Writes results/t5.txt, results/t5.json.
"""
import json
import math
import os
import sys
import time

import numpy as np

import d14_thresholds as TH

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'sim_c2'))
import c2lib as L  # noqa: E402

OUT, DATA = [], {}


def say(s=''):
    print(s, flush=True)
    OUT.append(s)


def run1d(sign, f0, k0, x0, steps, N):
    """massless rule A with coin angle sign[x] * chi; packet prepared for the unbroken pattern at x0"""
    chi = math.acos(f0*f0)
    th = sign*chi
    sigma = 15.0/k0
    R, Lw = L.smooth_band_packet(N, float(x0), sigma, k0, chi, -chi, band=+1, trial=(1.0, 0.0))
    R, Lw = L.step1d(R, Lw, np.cos(th), np.sin(th), steps)
    return np.abs(R)**2 + np.abs(Lw)**2


def stagger(N):
    return np.where(np.arange(N) % 2 == 0, 1.0, -1.0)


def part_a():
    say("== 5a. one parity slip in uniform f, 1D: share of a light packet turned back ==")
    res, ok, okk = {}, True, True
    N, x0, xs = 32768, 8000, 14001
    x = np.arange(N)
    for f0 in (0.999, 0.99, 0.9):
        row = {}
        for k0 in (0.1, 0.05, 0.025):
            sg = stagger(N)
            sg[xs:] *= -1
            steps = int((xs - x0 + 7*15/k0)/f0**2)
            steps += steps % 2
            d = run1d(sg, f0, k0, x0, steps, N)
            d0 = run1d(stagger(N), f0, k0, x0, steps, N)
            back = float(d[x < xs - 1].sum()/d.sum())
            back0 = float(d0[x < xs - 1].sum()/d0.sum())
            row[k0] = dict(back=back, back_no_slip=back0, ratio=back/(1 - f0**4), norm_err=abs(float(d.sum()) - 1))
        good = abs(row[0.025]['ratio'] - 1) <= TH.T5_SLIP_TOL
        kind = abs(row[0.1]['ratio']/row[0.025]['ratio'] - 1) <= TH.T5_SLIP_K_INDEPENDENT
        ok &= good
        okk &= kind
        res[f0] = row
        say(f"   f = {f0}: 1 - f^4 = {1 - f0**4:.4e}; turned back at k0 = 0.1, 0.05, 0.025: " + ', '.join(f"{row[k]['back']:.4e}" for k in (0.1, 0.05, 0.025))
            + f"  (ratio to 1 - f^4: " + ', '.join(f"{row[k]['ratio']:.4f}" for k in (0.1, 0.05, 0.025)) + f"; without the slip {row[0.025]['back_no_slip']:.1e})"
            + f": {'as registered' if good else 'NOT as registered'}")
    say(f"   pre-registered: 1 - f^4 within 10% at k0 = 0.025: {'as registered' if ok else 'NOT as registered'};  no fall with wavelength (ratio at k0 = 0.1 within 15% of that at 0.025): {'as registered' if okk else 'NOT as registered'}")
    U_earth = 6.96e-10                                # GM/(R c^2) at the Earth's surface (recalled constants)
    Rs = 4*U_earth
    say(f"   size in a real field: 1 - f^4 = 4U for weak fields.  At the Earth's surface U = {U_earth:.2e} [recalled], so each slip turns back {Rs:.1e} of the light, at every wavelength.")
    say(f"   with one slip per two cells (every cell has inserted once) light would be turned back within about {2/Rs:.1e} cells = {2/Rs*1.616e-35:.1e} m for Planck cells.")
    res['as_registered'] = bool(ok and okk)
    return res


def part_b():
    p = TH.T5_MANY_SLIPS
    say(f"\n== 5b. {p['n']} slips at random places in a 4000-cell stretch, f = {p['f']}, k0 = 0.05 ==")
    N, x0 = 32768, 5000
    x = np.arange(N)
    rng = np.random.default_rng(1405)
    pos = np.sort(rng.choice(np.arange(8000, 12000), size=p['n'], replace=False))
    sg = stagger(N)
    for q in pos:
        sg[q:] *= -1
    d = run1d(sg, p['f'], 0.05, x0, 12000, N)
    trans = float(d[(x > 12050) & (x < 22000)].sum())
    refl = float(d[(x < 7950) | (x > 26000)].sum())
    inside = float(d.sum()) - trans - refl
    single = (p['f']**4)**p['n']
    ok = single/3 <= trans <= single*3
    say(f"   after 12000 steps: transmitted {trans:.4f}, turned back {refl:.4f}, still inside {inside:.4f};  (f^4)^{p['n']} = {single:.4f} "
        f"(pre-registered: transmitted within x3 of it): {'as registered' if ok else 'NOT as registered'}")
    return dict(transmitted=trans, reflected=refl, inside=inside, single_pass=single, as_registered=bool(ok))


def bloch_speed(signs, f0, q=1e-3):
    """group speed (cells per step) at small wavenumber for a periodic sign pattern, from the exact Bloch matrix"""
    chi = math.acos(f0*f0)

    def phase(qq):
        W = np.eye(2, dtype=complex)
        for s in signs:
            c, sn = math.cos(s*chi), math.sin(s*chi)
            W = np.diag([np.exp(-1j*qq), np.exp(1j*qq)])@np.array([[c, 1j*sn], [1j*sn, c]])@W
        return math.acos(max(-1.0, min(1.0, 0.5*np.trace(W).real)))
    return (phase(q + 1e-5) - phase(q - 1e-5))/2e-5/len(signs)


def part_c():
    say("\n== 5c. every cell doubled, child copies its parent's sign (+ + - -): exact Bloch group speed at long wavelength ==")
    res, ok = {}, True
    for f0 in (0.999, 0.99, 0.9, 0.7):
        v2, v4 = bloch_speed((1, -1), f0), bloch_speed((1, 1, -1, -1), f0)
        guess = 2*f0**4 - 1
        good = abs(v4 - guess) <= TH.T5_DOUBLED_SPEED[1]
        ok &= good
        res[f0] = dict(speed_alternating=v2, speed_doubled=v4, f2=f0*f0, guess=guess)
        say(f"   f = {f0}: + - pattern {v2:.6f} (f^2 = {f0*f0:.6f});  + + - - pattern {v4:.6f};  my guess 2 f^4 - 1 = {guess:.6f}: {'as registered' if good else 'NOT as registered'}"
            f";  slowing (1 - speed) is {(1 - v4)/(1 - f0*f0):.3f} x that of the + - pattern")
    dev = max(abs(v['speed_doubled'] - f0**4) for f0, v in res.items())
    say(f"   pre-registered guess 2 f^4 - 1 within 0.005: {'as registered' if ok else 'NOT as registered'} (f = 0.999 only passes because the tolerance is wider than the difference there)")
    say(f"   what the Bloch matrix gives instead (POST-HOC reading): speed = f^4, largest deviation {dev:.1e}.  For weak fields the slowing of light doubles,")
    say("   so light bending and Shapiro delay would double once every cell has inserted a same-sign neighbour (stored rule A: 4.00 and 2.00, sim_c2 T2).")
    res['max_dev_from_f4'] = dev
    res['as_registered'] = bool(ok)
    return res


def part_d():
    say("\n== 5d. rescue: cells inserted in pairs (the + - order is never broken), 1D, f = 0.9, k0 = 0.05 ==")
    N, x0, xs = 32768, 8000, 14001
    x = np.arange(N)
    sg = np.insert(stagger(N - 2), xs, [stagger(N)[xs], -stagger(N)[xs]])
    steps = int((xs - x0 + 7*300)/0.81)
    steps += steps % 2
    d = run1d(sg, 0.9, 0.05, x0, steps, N)
    back = float(d[x < xs - 1].sum()/d.sum())
    ok = back <= TH.T5_PAIR_INSERT_R_MAX
    say(f"   pattern still alternates everywhere: {bool(np.all(sg[1:]*sg[:-1] < 0))}; share turned back {back:.1e} (pre-registered <= 1e-6): {'as registered' if ok else 'NOT as registered'}")
    return dict(back=back, as_registered=bool(ok))


def _mul(A, B):
    return (A[0]*B[0] + A[1]*B[2], A[0]*B[1] + A[1]*B[3], A[2]*B[0] + A[3]*B[2], A[2]*B[1] + A[3]*B[3])


def packet2d(Lx, Ly, xc, sigma, k, chi):
    """Gaussian in x, uniform in y, on the (even, even) sublattice, projected on one band of the one-tick Bloch matrix
    (construction of sim_c2/t6_wave2d.py packet(), first coin sign +)."""
    xe = np.arange(0, Lx, 2)
    X = np.repeat(xe[:, None], Ly//2, axis=1)
    g = np.exp(-((X - xc)/sigma)**2/4)*np.exp(1j*k*X)
    qx, qy = np.meshgrid(np.pi*np.fft.fftfreq(Lx//2), np.pi*np.fft.fftfreq(Ly//2), indexing='ij')
    cz, sz = math.cos(chi), math.sin(chi)
    one = np.ones_like(qx, dtype=complex)
    zp, zm = ((cz - 1j*sz)*one, 0*one, 0*one, (cz + 1j*sz)*one), ((cz + 1j*sz)*one, 0*one, 0*one, (cz - 1j*sz)*one)
    rx = (np.cos(qx) + 0j, -1j*np.sin(qx), -1j*np.sin(qx), np.cos(qx) + 0j)
    ry = (np.cos(qy) + 0j, -np.sin(qy) + 0j, np.sin(qy) + 0j, np.cos(qy) + 0j)
    W = _mul(_mul(ry, _mul(zm, _mul(ry, zp))), _mul(rx, _mul(zm, _mul(rx, zp))))
    Om = np.arccos(np.clip((0.5*(W[0] + W[3])).real, -1, 1))
    lam, lam2 = np.exp(-1j*Om), np.exp(1j*Om)
    den = lam - lam2
    den[np.abs(den) < 1e-14] = 1.0
    G1 = np.fft.fft2(g)
    p1, p2 = np.zeros((Lx, Ly), complex), np.zeros((Lx, Ly), complex)
    p1[::2, ::2], p2[::2, ::2] = np.fft.ifft2((W[0] - lam2)*G1/den), np.fft.ifft2(W[2]*G1/den)
    n = math.sqrt((np.abs(p1)**2 + np.abs(p2)**2).sum())
    return p1/n, p2/n


def part_e():
    say("\n== 5e. 2D checkerboard rule A, straight wall of slips (signs flipped for x >= 1000), light at normal incidence, k = 0.1 ==")
    Lx, Ly, xw = 2048, 16, 1000
    xi, yi = np.arange(Lx)[:, None], np.arange(Ly)[None, :]
    res, ok = {}, True
    for f0 in (0.99, 0.9):
        chi = math.acos(f0*f0)
        sg = np.where((xi + yi) % 2 == 0, 1.0, -1.0)
        ticks = int((400 + 6*60)/(2*f0*f0))
        out = {}
        for nm, wall in (('wall', True), ('no wall', False)):
            s2 = sg*np.where(xi >= xw, -1.0, 1.0) if wall else sg
            p1, p2 = packet2d(Lx, Ly, 600.0, 60.0, 0.1, chi)
            p1, p2 = L.step2d(p1, p2, s2*chi, ticks)
            d = (np.abs(p1)**2 + np.abs(p2)**2).sum(axis=1)
            out[nm] = (float(d[:xw - 2].sum()/d.sum()), float((d*np.arange(Lx)).sum()/d.sum()), abs(float(d.sum()) - 1))
        ratio = out['wall'][0]/(1 - f0**4)
        good = abs(ratio - 1) <= TH.T5_2D_WALL_TOL
        ok &= good
        res[f0] = dict(back=out['wall'][0], back_no_wall=out['no wall'][0], ratio=ratio, centre_no_wall=out['no wall'][1], norm_err=out['wall'][2])
        say(f"   f = {f0}: share left of the wall after {ticks} ticks {out['wall'][0]:.4e} (no wall: {out['no wall'][0]:.1e}, packet centre then at x = {out['no wall'][1]:.0f}); 1 - f^4 = {1 - f0**4:.4e}; ratio {ratio:.3f} "
            f"(pre-registered within 15% of 1): {'as registered' if good else 'NOT as registered'};  |norm^2 - 1| = {out['wall'][2]:.1e}")
    res['as_registered'] = bool(ok)
    return res


def main():
    t0 = time.time()
    DATA['a'] = part_a()
    DATA['b'] = part_b()
    DATA['c'] = part_c()
    DATA['d'] = part_d()
    DATA['e'] = part_e()
    say("\n== 5f. tetrahedral meshes (not run) ==")
    say("   Rule A needs every hop to join cells of opposite sign.  The cells of the adopted mesh are the vertices of tetrahedra, whose edges close in triangles,")
    say("   and no triangle can be two-coloured.  So rule A as written does not exist on that mesh, with or without insertion.")
    say("   Cheap mesh definition that would allow it (proposal, untested): let the walk live on vertices AND link midpoints, sign + on vertices and - on links, every hop")
    say("   going vertex -> link -> vertex.  That graph is two-coloured by construction, and a bisection (new vertex on a link, new links to the opposite vertices) keeps it so.")
    say("   Whether the walk on it is isotropic and still gives speed f^2 has not been tested.")
    DATA['runtime_s'] = time.time() - t0
    say(f"\n(runtime {DATA['runtime_s']:.0f} s)")
    json.dump(DATA, open(os.path.join(RES, 't5.json'), 'w'), indent=1, default=float)
    open(os.path.join(RES, 't5.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
