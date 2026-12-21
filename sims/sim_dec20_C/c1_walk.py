"""C1-W time domain on the regular torus (walk2d.c).  usage: c1_walk.py <worker 0|1>  -> results/walk_runs/<job>.json  (skips finished jobs)
jobs: free fall (K1 style; 2 theta x 4 directions x rho none | both), gravimeter (2 directions x 2 rho), 1D graded mesh (light, massive lag)."""
import json, math, os, sys, time
import numpy as np
import c_lib as L, c_walk as W, c_thresholds as TH

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'walk_runs')
os.makedirs(OUT, exist_ok=True)
RHOS = {'none': (0.0, 0.0), 'both': (TH.RHO, TH.RHO)}


def job_code():
    """kernel against the Bloch tick (random state, one tick, all four gadget settings) and the norm"""
    NX, NY, th = 24, 20, 0.07
    rng = np.random.default_rng(1)
    worst = wn = 0.0
    for rx, ry in ((0, 0), (0.3, 0), (0, 0.3), (0.3, 0.3)):
        p1 = rng.normal(size=(NY, NX)) + 1j*rng.normal(size=(NY, NX)); p2 = rng.normal(size=(NY, NX)) + 1j*rng.normal(size=(NY, NX))
        F1, F2 = np.fft.fft2(p1), np.fft.fft2(p2)
        m = L.tick(2*np.pi*np.fft.fftfreq(NX)[None, :], 2*np.pi*np.fft.fftfreq(NY)[:, None], th, rx, ry)
        G1, G2 = np.fft.ifft2(m[0]*F1 + m[1]*F2).ravel(), np.fft.ifft2(m[2]*F1 + m[3]*F2).ravel()
        q1, q2 = np.ascontiguousarray(p1.ravel()), np.ascontiguousarray(p2.ravel())
        n0 = (np.abs(q1)**2 + np.abs(q2)**2).sum()
        W.run(NX, NY, 1, np.full(NX*NY, th), rx, ry, q1, q2)
        worst = max(worst, float(np.abs(G1 - q1).max()), float(np.abs(G2 - q2).max()))
        W.run(NX, NY, 200, rng.uniform(0, 0.2, NX*NY), rx, ry, q1, q2)
        wn = max(wn, float(abs((np.abs(q1)**2 + np.abs(q2)**2).sum()/n0 - 1)))
    return dict(bloch=worst, norm=wn)


def job_fall(th0, d, rho):
    C = TH.W_FALL
    N, sig, g, T = C['N'], C['sig'], C['g'], C['T']
    rx, ry = RHOS[rho]
    n = np.array(d, float)/math.hypot(*d)
    c0 = N//2
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    th = th0*np.exp(-g*(n[0]*(x - c0) + n[1]*(y - c0)))
    p1, p2, (kx, ky, w) = W.packet2d(N, c0, c0, sig, th0, rx, ry)
    every = 16
    ts, pos = [0], [0.0]
    cx0, cy0, _ = W.centroid(N, p1, p2)
    for t in range(every, T + 1, every):
        W.run(N, N, every, th.ravel(), rx, ry, p1, p2)
        cx, cy, nn = W.centroid(N, p1, p2)
        ts.append(t); pos.append(n[0]*(cx - cx0) + n[1]*(cy - cy0))
    ts, pos = np.array(ts, float), np.array(pos)
    a_wave = 2*np.polyfit(ts, pos, 2)[0]
    tr, pr = W.ray_bundle(kx, ky, w, th0, g, n, rx, ry, T, every)
    a_ray = 2*np.polyfit(tr.astype(float), pr, 2)[0]
    edge = float((np.abs(p1)**2 + np.abs(p2)**2).reshape(N, N)[:, :8].sum() + (np.abs(p1)**2 + np.abs(p2)**2).reshape(N, N)[:8, :].sum())
    return dict(th=th0, dir=list(d), rho=rho, a_wave=a_wave, a_ray=a_ray, g=g, F_wave=a_wave/(4*g), F_ray=a_ray/(4*g), F_band=L.fall_factor(th0, rx, ry, math.atan2(d[1], d[0])),
                nerr=abs(nn - 1), rays=len(w), edge=edge, fall_cells=float(pos[-1]))


def job_grav(d, rho):
    C = TH.W_GRAV
    N, sig, g, T, th0 = C['N'], C['sig'], C['g'], C['T'], C['th']
    rx, ry = RHOS[rho]
    nrm = math.hypot(*d)
    n = np.array(d, float)/nrm
    c0 = N//2
    half = int(round(C['sep']/2/nrm))                     # whole-cell offsets +-half x d
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    th = th0*np.exp(-g*(n[0]*(x - c0) + n[1]*(y - c0)))
    r1, r2, (kx, ky, w) = W.packet2d(N, c0, c0, sig, th0, rx, ry)
    init = (r1.copy(), r2.copy())
    W.run(N, N, T, np.full(N*N, th0), rx, ry, r1, r2)      # reference (uniform coin angle), centred; translated below
    out = {}
    for name, sgn in (('1', -1), ('2', +1)):
        sx, sy = sgn*half*d[0], sgn*half*d[1]
        roll = lambda a: np.ascontiguousarray(np.roll(np.roll(a.reshape(N, N), sy, axis=0), sx, axis=1).ravel())
        p1, p2 = roll(init[0]), roll(init[1])
        W.run(N, N, T, th.ravel(), rx, ry, p1, p2)
        ov = np.vdot(roll(r1), p1) + np.vdot(roll(r2), p2)
        f = math.exp(-g*(n[0]*sx + n[1]*sy))
        pred = -T*float(w @ (L.energy(kx, ky, th0*f, rx, ry) - L.energy(kx, ky, th0, rx, ry)))
        out[name] = dict(phase=float(np.angle(ov)), vis=float(abs(ov)), f=f, pred=pred, nerr=float(abs((np.abs(p1)**2 + np.abs(p2)**2).sum() - 1)))
    dphi, dpred = out['1']['phase'] - out['2']['phase'], out['1']['pred'] - out['2']['pred']
    naive = -4*th0*(out['1']['f'] - out['2']['f'])*T
    d_ = 1e-4
    wth = float(w @ (L.energy(kx, ky, th0*(1 + d_), rx, ry) - L.energy(kx, ky, th0*(1 - d_), rx, ry)))/(2*d_)     # <th dE/dth> over the packet
    return dict(dir=list(d), rho=rho, dphi=dphi, pred=dpred, naive=naive, sep=2*half*nrm, packets=out, w_th=wth, E0=4*th0)


def make_mesh(Ufun, X, th0):
    """sim_tenflow/m1_regress_lib.make_mesh: cells with density exp(2U) per coordinate length on a ring [0, X); coin angle th0 exp(-U)"""
    xs = np.linspace(0.0, X, 40*int(X) + 1)
    dens = np.exp(2*Ufun(xs))
    n = np.concatenate([[0.0], np.cumsum(0.5*(dens[1:] + dens[:-1])*np.diff(xs))])
    N = int(np.floor(n[-1] + 1e-9))
    xc = np.interp(np.arange(N) + 0.5, n, xs)
    return xc, th0*np.exp(-Ufun(xc))


def packet1d(N, i0, sig, k0, th0, rx):
    j = np.arange(N)
    g = np.exp(-((j - i0)**2)/(4*sig*sig) + 1j*k0*(j - i0))
    if th0 == 0.0:                                         # light: pure +x mover (a = p1 + p2)
        p = g/np.linalg.norm(g)/math.sqrt(2)
        return np.ascontiguousarray(p.astype(complex)), np.ascontiguousarray(p.astype(complex)), None
    Gk = np.fft.fft(g)
    kk = 2*np.pi*np.fft.fftfreq(N)
    keep = np.abs(kk - k0) < 7.0/sig
    s1, s2, _E = L.spinor(kk[keep], 0.0, th0, rx, 0.0)
    F1, F2 = np.zeros(N, complex), np.zeros(N, complex)
    F1[keep], F2[keep] = Gk[keep]*s1, Gk[keep]*s2
    p1, p2 = np.fft.ifft(F1), np.fft.ifft(F2)
    nrm = math.sqrt(float((np.abs(p1)**2 + np.abs(p2)**2).sum()))
    w = np.abs(Gk[keep])**2
    return np.ascontiguousarray(p1/nrm), np.ascontiguousarray(p2/nrm), (kk[keep], w/w.sum())


def job_mesh1d(rho, variant='registered'):
    C = dict(TH.W_MESH1D)
    if variant == 'posthoc':          # POST-HOC (after the registered run was seen): m1's own ratio of wavelength to bump width, 2 k w = 3
        C.update(th=0.05, k=0.05)
    rx = RHOS[rho][0]
    U0, wd, X = C['U0'], C['w'], C['X']
    Ub = lambda x: U0/(1 + ((x - X/2)/wd)**2)
    flat = lambda x: 0.0*x
    res = dict(rho=rho, variant=variant, th=C['th'], k=C['k'])
    # ---- light: th = 0, from x = 1500 to 2500
    xc, th = make_mesh(Ub, X, 0.0)
    idx = lambda xq, xc=xc: float(np.interp(xq, xc, np.arange(len(xc))))
    xa, xb = X/2 - 500.0, X/2 + 500.0
    ia = int(round(idx(xa)))
    T = int(round((idx(xb) - idx(xa))/2))
    p1, p2, _ = packet1d(len(xc), ia, 60.0, 0.0, 0.0, rx)
    W.run(len(xc), 1, T, th, rx, RHOS[rho][1], p1, p2)
    dens = np.abs(p1)**2 + np.abs(p2)**2
    cen = float(dens @ np.arange(len(xc)))
    xi = np.linspace(xa, xb, 200001)
    intU = float(np.sum(0.5*(Ub(xi[1:]) + Ub(xi[:-1]))*np.diff(xi)))
    res['light'] = dict(T=T, advance=cen - ia, speed_err=(cen - ia)/(2*T) - 1, cells=idx(xb) - idx(xa), delay_cells=(idx(xb) - idx(xa)) - (xb - xa), intU=intU,
                        shapiro=((idx(xb) - idx(xa)) - (xb - xa))/intU, back=float(dens[:ia - 600].sum()), nerr=float(abs(dens.sum() - 1)))
    # ---- massive packet: lag behind the flat mesh, against the bundle of band rays in cell-index space
    th0, k0, sig, Tm = C['th'], C['k'], C['sig'], C['T']
    adv, ray = {}, {}
    for name, Uf in (('bump', Ub), ('flat', flat)):
        xc, th = make_mesh(Uf, X, th0)
        i0 = int(np.searchsorted(xc, C['xa']))
        p1, p2, (kk, w) = packet1d(len(xc), i0, sig, k0, th0, rx)
        W.run(len(xc), 1, Tm, th, rx, RHOS[rho][1], p1, p2)
        dens = np.abs(p1)**2 + np.abs(p2)**2
        adv[name] = float(dens @ xc) - xc[i0]
        # POST-HOC reading (added after the first run, kept in results/walk_runs_first/): the part reflected by the bump (probability ~1e-4, but
        # ~1400 cells behind) drags the centroid; 'fwd' = centroid of what is beyond the bump's centre, 'refl' = probability left before x = X/2 - 300
        fw = xc > X/2
        adv[name + '_fwd'] = float((dens*xc)[fw].sum()/dens[fw].sum()) - xc[i0]
        adv[name + '_refl'] = float(dens[xc < X/2 - 300].sum())
        res['nerr_' + name] = float(abs(dens.sum() - 1))
        dth = np.gradient(th)
        ii, k = np.full(len(kk), float(i0)), kk.copy()
        ar = np.arange(len(xc))

        def rhs(ii, k):
            t_ = np.interp(ii, ar, th)
            h = 1e-5
            ek = (L.energy(k + h, 0.0, t_, rx, 0.0) - L.energy(k - h, 0.0, t_, rx, 0.0))/(2*h)
            et = (L.energy(k, 0.0, t_*(1 + 1e-5), rx, 0.0) - L.energy(k, 0.0, t_*(1 - 1e-5), rx, 0.0))/(2e-5*t_)
            return ek, -et*np.interp(ii, ar, dth)
        for _t in range(Tm):
            a = rhs(ii, k); b = rhs(ii + 0.5*a[0], k + 0.5*a[1]); c = rhs(ii + 0.5*b[0], k + 0.5*b[1]); d = rhs(ii + c[0], k + c[1])
            ii, k = ii + (a[0] + 2*b[0] + 2*c[0] + d[0])/6, k + (a[1] + 2*b[1] + 2*c[1] + d[1])/6
        ray[name] = float(w @ np.interp(ii, ar, xc)) - xc[i0]
    res['massive'] = dict(lag_wave=adv['flat'] - adv['bump'], lag_ray=ray['flat'] - ray['bump'], adv_flat=adv['flat'], ray_flat=ray['flat'],
                          lag_wave_fwd=adv['flat_fwd'] - adv['bump_fwd'], reflected=adv['bump_refl'] - adv['flat_refl'], behind_flat=adv['flat_refl'])
    return res


JOBS = [('code', job_code, ())]
for th0 in TH.W_FALL['thetas']:
    for d in TH.W_FALL['dirs']:
        for rho in ('none', 'both'):
            JOBS.append((f'fall_th{th0}_d{d[0]}{d[1]}_{rho}', job_fall, (th0, d, rho)))
for d in TH.W_GRAV['dirs']:
    for rho in ('none', 'both'):
        JOBS.append((f'grav_d{d[0]}{d[1]}_{rho}', job_grav, (d, rho)))
for rho in ('none', 'both'):
    JOBS.append((f'mesh1d_{rho}', job_mesh1d, (rho,)))
for rho in ('none', 'both'):
    JOBS.append((f'mesh1d_posthoc_{rho}', job_mesh1d, (rho, 'posthoc')))

if __name__ == '__main__':
    worker = int(sys.argv[1])
    for i, (name, fn, args) in enumerate(JOBS):
        path = os.path.join(OUT, name + '.json')
        if i % 2 != worker or os.path.exists(path):
            continue
        t0 = time.time()
        r = fn(*args)
        r['runtime_s'] = time.time() - t0
        json.dump(r, open(path, 'w'), indent=1, default=float)
        print(name, f'{time.time() - t0:.1f} s', flush=True)
