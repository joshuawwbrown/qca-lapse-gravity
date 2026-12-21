"""T6 (amendment A6): 2D wave packet of rule A past a mass, on a window that follows the packet.
usage: t6_wave2d.py mass | vac | rays | combine"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

import thresholds as TH

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
G = TH.WAVE2D
r2 = 1/math.sqrt(2)


def fval(x, y):
    return np.exp(-G['a']/np.sqrt(x*x + y*y + G['rc']**2))


def mul(A, B):
    return (A[0]*B[0] + A[1]*B[2], A[0]*B[1] + A[1]*B[3], A[2]*B[0] + A[3]*B[2], A[2]*B[1] + A[3]*B[3])


def bloch(qx, qy, chi):
    """one-tick Bloch matrix on the (even, even) sublattice, massless, first coin sign +; arrays over q"""
    cz, sz = math.cos(chi), math.sin(chi)
    one = np.ones_like(qx, dtype=complex)
    zp = ((cz - 1j*sz)*one, 0*one, 0*one, (cz + 1j*sz)*one)          # exp(-i chi sigma_z)
    zm = ((cz + 1j*sz)*one, 0*one, 0*one, (cz - 1j*sz)*one)
    rx = (np.cos(qx) + 0j, -1j*np.sin(qx), -1j*np.sin(qx), np.cos(qx) + 0j)
    ry = (np.cos(qy) + 0j, -np.sin(qy) + 0j, np.sin(qy) + 0j, np.cos(qy) + 0j)
    Bx = mul(rx, mul(zm, mul(rx, zp)))
    By = mul(ry, mul(zm, mul(ry, zp)))
    return mul(By, Bx)


def packet(xs_abs, ys_abs):
    Lx, Ly = G['Lx'], G['Ly']
    xe, ye = np.arange(0, Lx, 2), np.arange(0, Ly, 2)
    X, Y = np.meshgrid(xe, ye, indexing='ij')
    g = np.exp(-((X - Lx/2)/G['sigma_x'])**2/4 - ((Y - Ly/2)/G['sigma_y'])**2/4)*np.exp(1j*G['k']*X)
    qx, qy = np.meshgrid(np.pi*np.fft.fftfreq(Lx//2), np.pi*np.fft.fftfreq(Ly//2), indexing='ij')
    f0 = float(fval(xs_abs, ys_abs))
    W = bloch(qx, qy, math.acos(f0*f0))
    Om = np.arccos(np.clip((0.5*(W[0] + W[3])).real, -1, 1))
    lam, lam2 = np.exp(-1j*Om), np.exp(1j*Om)
    den = lam - lam2
    den[np.abs(den) < 1e-14] = 1.0
    G1 = np.fft.fft2(g)
    P1, P2 = (W[0] - lam2)*G1/den, W[2]*G1/den                    # projector applied to the trial spinor (1, 0)
    p1 = np.zeros((Lx, Ly), complex)
    p2 = np.zeros((Lx, Ly), complex)
    p1[::2, ::2], p2[::2, ::2] = np.fft.ifft2(P1), np.fft.ifft2(P2)
    n = math.sqrt((np.abs(p1)**2 + np.abs(p2)**2).sum())
    return p1/n, p2/n


def measure(p1, p2):
    Lx, Ly = G['Lx'], G['Ly']
    a1, a2 = np.fft.fft2(p1[::2, ::2]), np.fft.fft2(p2[::2, ::2])
    w = np.abs(a1)**2 + np.abs(a2)**2
    qx, qy = np.meshgrid(np.pi*np.fft.fftfreq(Lx//2), np.pi*np.fft.fftfreq(Ly//2), indexing='ij')
    fwd = qx > 0
    wf = np.where(fwd, w, 0.0)
    d = np.abs(p1)**2 + np.abs(p2)**2
    xw = np.arange(Lx)[:, None]
    yw = np.arange(Ly)[None, :]
    n2 = float(d.sum())
    return dict(qx=float((wf*qx).sum()/wf.sum()), qy=float((wf*qy).sum()/wf.sum()), back_share=float(1 - wf.sum()/w.sum()), xc=float((d*xw).sum()/n2), yc=float((d*yw).sum()/n2),
                sy=float(math.sqrt((d*(yw - (d*yw).sum()/n2)**2).sum()/n2)), norm2=n2, off_sublattice=float(n2 - d[::2, ::2].sum()))


def run(mode):
    Lx, Ly, nt = G['Lx'], G['Ly'], G['ticks']
    x0 = -G['X'] - Lx/2                    # absolute x of window column 0 (even)
    y0 = G['b'] - Ly/2                     # absolute y of window row 0 (even)
    p1, p2 = packet(-G['X'], G['b']) if mode == 'mass' else packet(1e12, 1e12)
    xi, yi = np.arange(Lx)[:, None], np.arange(Ly)[None, :]
    sgn = np.where((xi + yi) % 2 == 0, 1.0, -1.0)
    yabs2 = (y0 + yi)**2 + G['rc']**2
    log = [dict(t=0, x0=x0, **measure(p1, p2))]
    t0 = time.time()
    for t in range(nt):
        if mode == 'mass':
            f2 = np.exp(-2*G['a']/np.sqrt((x0 + xi)**2 + yabs2))           # cos chi = f^2
            e = f2 - 1j*sgn*np.sqrt(1 - f2*f2)                               # exp(-i sgn chi)
            ec = np.conj(e)
        for axis in (0, 1):
            for _rep in range(2):
                if mode == 'mass':
                    p1, p2 = e*p1, ec*p2
                if axis == 0:
                    a, b = p1 + p2, p1 - p2                                  # (the two factors 1/sqrt2 are applied as one exact 0.5)
                    a, b = np.roll(a, 1, 0), np.roll(b, -1, 0)
                    p1, p2 = (a + b)*0.5, (a - b)*0.5
                else:
                    a, b = p1 - 1j*p2, p1 + 1j*p2
                    a, b = np.roll(a, 1, 1), np.roll(b, -1, 1)
                    p1, p2 = (a + b)*0.5, 0.5j*(a - b)
        p1, p2 = np.roll(p1, -2, 0), np.roll(p2, -2, 0)                       # the window follows the packet
        x0 += 2
        if (t + 1) % 100 == 0 or t + 1 == nt:
            log.append(dict(t=t + 1, x0=x0, **measure(p1, p2)))
            print(mode, t + 1, f"{time.time() - t0:.0f} s", log[-1]['qy'], log[-1]['xc'], log[-1]['norm2'] - 1, flush=True)
    d = (np.abs(p1)**2 + np.abs(p2)**2)
    np.save(os.path.join(RES, f't6_{mode}_density.npy'), d[::2, ::2].astype(np.float32))
    json.dump(dict(log=log, runtime_s=time.time() - t0), open(os.path.join(RES, f't6_{mode}.json'), 'w'), indent=1)


# ---------------------------------------------------------------- rays of the same dispersion
def parts(qx, qy, c2):
    Sx, Sy = math.sin(qx)**2, math.sin(qy)**2
    Ax, Ay = 1 - Sx*(1 + c2), 1 - Sy*(1 + c2)
    C = Ax*Ay - Sx*Sy*(1 - c2*c2)
    s2x, s2y = math.sin(2*qx), math.sin(2*qy)
    return C, -(1 + c2)*s2x*Ay - s2x*Sy*(1 - c2*c2), -(1 + c2)*s2y*Ax - s2y*Sx*(1 - c2*c2), -Sx*Ay - Sy*Ax + 2*c2*Sx*Sy


def rhs_mass(_t, y):
    x, yy, qx, qy = y
    rr = math.sqrt(x*x + yy*yy + G['rc']**2)
    f = math.exp(-G['a']/rr)
    C, Cx, Cy, Cc = parts(qx, qy, 2*f**4 - 1)
    s = math.sqrt(1 - C*C)
    dWdf = -Cc/s*8*f**3
    dfr = f*G['a']/rr**3
    return [-Cx/s, -Cy/s, -dWdf*dfr*x, -dWdf*dfr*yy]


def rhs_vac(_t, y):
    C, Cx, Cy, _ = parts(y[2], y[3], 1.0)
    s = math.sqrt(1 - C*C)
    return [-Cx/s, -Cy/s, 0.0, 0.0]


def rays():
    nt = G['ticks']
    hy, wy = np.polynomial.hermite.hermgauss(7)
    hx, wx = np.polynomial.hermite.hermgauss(3)
    out = {}
    for mode, rhs in (('mass', rhs_mass), ('vac', rhs_vac)):
        st = measure(*(packet(-G['X'], G['b']) if mode == 'mass' else packet(1e12, 1e12)))   # the packet's own start values
        yc, qyc, qxc = G['b'] - G['Ly']/2 + st['yc'], st['qy'], st['qx']
        acc = np.zeros(5)
        wsum = 0.0
        for i, (u, wu) in enumerate(zip(hy, wy)):                 # y offset, density std sigma_y
            for j, (v, wv) in enumerate(zip(hy, wy)):             # q_y offset, std 1/(2 sigma_y)
                for l, (z, wz) in enumerate(zip(hx, wx)):         # q_x offset, std 1/(2 sigma_x)
                    y0 = [-G['X'], yc + math.sqrt(2)*G['sigma_y']*u, qxc + math.sqrt(2)*z/(2*G['sigma_x']), qyc + math.sqrt(2)*v/(2*G['sigma_y'])]
                    sol = solve_ivp(rhs, [0, nt], y0, method='DOP853', rtol=1e-11, atol=1e-11)
                    yf = sol.y[:, -1]
                    w = wu*wv*wz
                    acc += w*np.array([yf[0], yf[1], yf[2], yf[3], y0[2]])
                    wsum += w
        m = acc/wsum
        c = solve_ivp(rhs, [0, nt], [-G['X'], G['b'], G['k'], 0.0], method='DOP853', rtol=1e-11, atol=1e-11).y[:, -1]
        out[mode] = dict(x=m[0], y=m[1], qx=m[2], qy=m[3], qx0=m[4], qy0=qyc, y0=yc, centre=dict(x=c[0], y=c[1], qx=c[2], qy=c[3]))
    json.dump(out, open(os.path.join(RES, 't6_rays.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


def combine():
    OUT = []

    def say(s=''):
        print(s)
        OUT.append(s)
    m = json.load(open(os.path.join(RES, 't6_mass.json')))
    v = json.load(open(os.path.join(RES, 't6_vac.json')))
    r = json.load(open(os.path.join(RES, 't6_rays.json')))
    a, b, X = G['a'], G['b'], G['X']
    h = math.hypot(X, b)
    m0, m1, v1 = m['log'][0], m['log'][-1], v['log'][-1]
    defl_w = -(m1['qy'] - m0['qy'])/m1['qx']
    lag_w = (v1['x0'] + v1['xc']) - (m1['x0'] + m1['xc'])
    defl_r = -(r['mass']['qy'] - r['mass']['qy0'])/r['mass']['qx']
    lag_r = r['vac']['x'] - r['mass']['x']
    defl_c = -r['mass']['centre']['qy']/r['mass']['centre']['qx']
    lag_c = r['vac']['centre']['x'] - r['mass']['centre']['x']
    nd = max(abs(e['norm2'] - 1) for e in m['log'] + v['log'])
    ok = abs(defl_w/defl_r - 1) <= 0.01 and abs(lag_w/lag_r - 1) <= 0.01 and nd <= TH.NORM_TOL
    say(f"== T6 2D wave packet of rule A past a mass: a = {a}, b = {b:.0f}, path -{X:.0f}..+{X:.0f} cells, core {G['rc']}, k = {G['k']}, {G['ticks']} ticks, window {G['Lx']} x {G['Ly']} ==")
    say(f"   deflection: wave {defl_w:.6e} rad, ray bundle of own dispersion {defl_r:.6e}, wave/bundle - 1 = {defl_w/defl_r - 1:+.2e} (needed within 1e-02)")
    say(f"   lag behind the f = 1 run: wave {lag_w:.4f} cells, ray bundle {lag_r:.4f}, wave/bundle - 1 = {lag_w/lag_r - 1:+.2e} (needed within 1e-02)")
    say(f"   largest |norm^2 - 1| in either run {nd:.1e} (needed <= {TH.NORM_TOL:.0e}); share at q_x < 0 at the end {m1['back_share']:.1e}; norm off the starting sublattice {m1['off_sublattice']:.1e}; "
        f"packet width in y: {m0['sy']:.0f} -> {m1['sy']:.0f} cells (f = 1 run: {v1['sy']:.0f})")
    say(f"   {'PASS' if ok else 'FAIL'}")
    say(f"   no pass mark: centre ray bending x b/a/(X/h) = {defl_c*b/a/(X/h):.4f} (wave: {defl_w*b/a/(X/h):.4f}); lag/(a ln((X+h)/(-X+h))): centre ray {lag_c/(a*math.log((X + h)/(-X + h))):.4f}, wave {lag_w/(a*math.log((X + h)/(-X + h))):.4f}")
    say(f"   (runtimes: mass {m['runtime_s']:.0f} s, f = 1 {v['runtime_s']:.0f} s)")
    json.dump(dict(defl_wave=defl_w, defl_bundle=defl_r, lag_wave=lag_w, lag_bundle=lag_r, norm_dev=nd, defl_centre_norm=defl_c*b/a/(X/h), defl_wave_norm=defl_w*b/a/(X/h),
                   lag_centre_norm=lag_c/(a*math.log((X + h)/(-X + h))), lag_wave_norm=lag_w/(a*math.log((X + h)/(-X + h))), ok=bool(ok)), open(os.path.join(RES, 't6.json'), 'w'), indent=1)
    open(os.path.join(RES, 't6.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    {'mass': lambda: run('mass'), 'vac': lambda: run('vac'), 'rays': rays, 'combine': combine}[sys.argv[1]]()
